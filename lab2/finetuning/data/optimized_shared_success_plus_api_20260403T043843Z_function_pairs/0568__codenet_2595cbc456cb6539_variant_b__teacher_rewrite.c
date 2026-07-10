/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0568
 * Dataset record id: teacher::codenet_2595cbc456cb6539_variant_b::grounded_direct_v1
 * sample_id: codenet_2595cbc456cb6539_variant_b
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
int graph_reachable_block_dfs(const int *adj_matrix, int nV, int src, int dest, int *visited, int *stack) {
    int v;
    int top = 0;

    if (!adj_matrix || !visited || !stack || nV <= 0) return 0;
    if (src < 0 || src >= nV || dest < 0 || dest >= nV) return 0;

    for (v = 0; v < nV; ++v) {
        visited[v] = -1;
    }

    visited[src] = src;
    stack[top++] = src;

    while (top > 0) {
        int u = stack[--top];
        int col;

        if (u == dest) return 1;

        for (col = 0; col < nV; col += 8) {
            int stop = col + 8;
            int c;
            if (stop > nV) stop = nV;

            for (c = col; c < stop; ++c) {
                int edge = adj_matrix[u * nV + c];
                if (edge != 0 && visited[c] < 0) {
                    visited[c] = u;
                    stack[top++] = c;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int graph_reachable_block_dfs(const int *adj_matrix, int nV, int src, int dest, int *visited, int *stack)
{
    int v;
    int top = 0;

    if (!adj_matrix || !visited || !stack || nV <= 0) return 0;
    if (src < 0 || src >= nV || dest < 0 || dest >= nV) return 0;

    for (v = 0; v < nV; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nV - v));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(visited + v, vneg1, vl);
        v += (int)vl;
    }

    visited[src] = src;
    stack[top++] = src;

    while (top > 0) {
        int u = stack[--top];
        const int *row_ptr;

        if (u == dest) return 1;

        row_ptr = adj_matrix + u * nV;

        for (int col = 0; col < nV; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nV - col));
            vint32m1_t vedge = __riscv_vle32_v_i32m1(row_ptr + col, vl);
            vint32m1_t vvis = __riscv_vle32_v_i32m1(visited + col, vl);
            vbool32_t m_edge = __riscv_vmsne_vx_i32m1_b32(vedge, 0, vl);
            vbool32_t m_unvis = __riscv_vmslt_vx_i32m1_b32(vvis, 0, vl);
            vbool32_t m_cand = __riscv_vmand_mm_b32(m_edge, m_unvis, vl);

            size_t nsel = __riscv_vcpop_m_b32(m_cand, vl);
            if (nsel) {
                vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
                vidx = __riscv_vadd_vx_u32m1(vidx, (unsigned int)col, vl);
                vuint32m1_t vsel = __riscv_vcompress_vm_u32m1(vidx, m_cand, vl);

                int base_top = top;
                size_t vl2 = __riscv_vsetvl_e32m1(nsel);
                __riscv_vse32_v_u32m1((unsigned int *)(stack + base_top), vsel, vl2);
                for (size_t t = 0; t < nsel; ++t) {
                    int c = stack[base_top + (int)t];
                    visited[c] = u;
                }
                top = base_top + (int)nsel;
            }

            col += (int)vl;
        }
    }

    return 0;
}
