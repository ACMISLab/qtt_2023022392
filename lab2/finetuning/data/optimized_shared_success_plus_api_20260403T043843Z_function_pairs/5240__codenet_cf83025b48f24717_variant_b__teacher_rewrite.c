/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5240
 * Dataset record id: teacher::codenet_cf83025b48f24717_variant_b::grounded_direct_v1
 * sample_id: codenet_cf83025b48f24717_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int find_reachable_vertex_blocked(const int *adj, int n, int src, int dest, int *parent, int *stack)
{
    int i;
    int top = 0;

    if (n <= 0 || src < 0 || src >= n || dest < 0 || dest >= n)
        return 0;

    for (i = 0; i < n; ++i)
        parent[i] = -1;

    if (src == dest) {
        parent[src] = src;
        return 1;
    }

    parent[src] = src;
    stack[top++] = src;

    while (top > 0) {
        int v = stack[--top];
        int row_base = v * n;
        int col_block_start;

        for (col_block_start = 0; col_block_start < n; col_block_start += 8) {
            int col_block_end = col_block_start + 8;
            int w;

            if (col_block_end > n)
                col_block_end = n;

            for (w = col_block_start; w < col_block_end; ++w) {
                if (adj[row_base + w] != 0 && parent[w] == -1) {
                    parent[w] = v;
                    if (w == dest)
                        return 1;
                    stack[top++] = w;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_reachable_vertex_blocked(const int *adj, int n, int src, int dest, int *parent, int *stack)
{
    int top = 0;

    if (n <= 0 || src < 0 || src >= n || dest < 0 || dest >= n)
        return 0;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(parent + i, vneg1, vl);
        i += (int)vl;
    }

    if (src == dest) {
        parent[src] = src;
        return 1;
    }

    parent[src] = src;
    stack[top++] = src;

    while (top > 0) {
        int v = stack[--top];
        int row_base = v * n;
        const int *row = adj + row_base;

        for (int col = 0; col < n; ) {
            int chunk = n - col;
            if (col <= dest) {
                int until_dest = dest - col + 1;
                if (until_dest < chunk) chunk = until_dest;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)chunk);

            vint32m1_t v_adj = __riscv_vle32_v_i32m1((const int32_t *)(row + col), vl);
            vbool32_t m_edge = __riscv_vmsne_vx_i32m1_b32(v_adj, 0, vl);
            if (__riscv_vfirst_m_b32(m_edge, vl) < 0) {
                col += (int)vl;
                continue;
            }

            vint32m1_t v_par = __riscv_vle32_v_i32m1((const int32_t *)(parent + col), vl);
            vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(v_par, -1, vl);
            vbool32_t m_new = __riscv_vmand_mm_b32(m_edge, m_unvis, vl);
            if (__riscv_vfirst_m_b32(m_new, vl) < 0) {
                col += (int)vl;
                continue;
            }

            vint32m1_t vv = __riscv_vmv_v_x_i32m1(v, vl);
            __riscv_vse32_v_i32m1_m(m_new, (int32_t *)(parent + col), vv, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)col, vl);
            vbool32_t m_is_dest = __riscv_vmseq_vx_u32m1_b32(v_idx, (uint32_t)dest, vl);
            vbool32_t m_push = __riscv_vmand_mm_b32(m_new, __riscv_vmnot_m_b32(m_is_dest, vl), vl);

            if (__riscv_vfirst_m_b32(m_push, vl) >= 0) {
                size_t n_push = __riscv_vcpop_m_b32(m_push, vl);
                if (n_push) {
                    vuint32m1_t v_packed = __riscv_vcompress_vm_u32m1(v_idx, m_push, vl);
                    size_t vl_store = __riscv_vsetvl_e32m1(n_push);
                    __riscv_vse32_v_u32m1((uint32_t *)(stack + top), v_packed, vl_store);
                    top += (int)n_push;
                }
            }

            vbool32_t m_dest = __riscv_vmand_mm_b32(m_new, m_is_dest, vl);
            if (__riscv_vfirst_m_b32(m_dest, vl) >= 0)
                return 1;

            col += (int)vl;
        }
    }

    return 0;
}
