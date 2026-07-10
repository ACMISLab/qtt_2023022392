/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2093
 * Dataset record id: teacher::codenet_4b6ad7a1dba7af1f_variant_b::grounded_direct_v1
 * sample_id: codenet_4b6ad7a1dba7af1f_variant_b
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
int prim_dense_partial(const int *graph, int vertices, int stride, int start_vertex, int max_steps,
                       int *min_edge, int *parent, unsigned char *in_tree)
{
    if (!graph || !min_edge || !parent || !in_tree) return -1;
    if (vertices <= 0 || stride < vertices) return -1;
    if (start_vertex < 0 || start_vertex >= vertices) return -1;

    const int INF = 0x3f3f3f3f;
    for (int i = 0; i < vertices; ++i) {
        in_tree[i] = 0;
        min_edge[i] = graph[i * stride + start_vertex];
        parent[i] = start_vertex;
    }
    in_tree[start_vertex] = 1;
    min_edge[start_vertex] = 0;
    parent[start_vertex] = start_vertex;

    int steps = max_steps;
    if (steps < 0 || steps > vertices - 1) steps = vertices - 1;

    int total_weight = 0;
    for (int step = 0; step < steps; ++step) {
        int next_vertex = -1;
        int next_cost = INF;

        for (int v = 0; v < vertices; ++v) {
            if (!in_tree[v] && min_edge[v] < next_cost) {
                next_cost = min_edge[v];
                next_vertex = v;
            }
        }

        if (next_vertex < 0 || next_cost >= INF) break;

        in_tree[next_vertex] = 1;
        total_weight += next_cost;

        for (int base = 0; base < vertices; base += 16) {
            int end = base + 16;
            if (end > vertices) end = vertices;
            for (int v = base; v < end; ++v) {
                int w = graph[v * stride + next_vertex];
                if (!in_tree[v] && w < min_edge[v]) {
                    min_edge[v] = w;
                    parent[v] = next_vertex;
                }
            }
        }
    }

    return total_weight;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prim_dense_partial(const int *graph, int vertices, int stride, int start_vertex, int max_steps, int *min_edge, int *parent, unsigned char *in_tree)
{
    if (!graph || !min_edge || !parent || !in_tree) return -1;
    if (vertices <= 0 || stride < vertices) return -1;
    if (start_vertex < 0 || start_vertex >= vertices) return -1;

    const int INF = 0x3f3f3f3f;
    ptrdiff_t row_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < vertices; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(vertices - i));
        const int *gptr = graph + (ptrdiff_t)i * (ptrdiff_t)stride + (ptrdiff_t)start_vertex;
        vint32m1_t gcol = __riscv_vlse32_v_i32m1(gptr, row_byte_stride, vl);
        __riscv_vse32_v_i32m1(min_edge + i, gcol, vl);

        vint32m1_t pinit = __riscv_vmv_v_x_i32m1(start_vertex, vl);
        __riscv_vse32_v_i32m1(parent + i, pinit, vl);

        vuint8mf4_t z = __riscv_vmv_v_x_u8mf4(0, vl);
        __riscv_vse8_v_u8mf4(in_tree + i, z, vl);
        i += (int)vl;
    }

    in_tree[start_vertex] = 1;
    min_edge[start_vertex] = 0;
    parent[start_vertex] = start_vertex;

    int steps = max_steps;
    if (steps < 0 || steps > vertices - 1) steps = vertices - 1;

    int total_weight = 0;
    for (int step = 0; step < steps; ++step) {
        int next_vertex = -1;
        int next_cost = INF;

        for (int v = 0; v < vertices; ++v) {
            if (!in_tree[v] && min_edge[v] < next_cost) {
                next_cost = min_edge[v];
                next_vertex = v;
            }
        }

        if (next_vertex < 0 || next_cost >= INF) break;

        in_tree[next_vertex] = 1;
        total_weight += next_cost;

        for (int base = 0; base < vertices; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vertices - base));

            vuint8mf4_t it = __riscv_vle8_v_u8mf4(in_tree + base, vl);
            vbool32_t m_free = __riscv_vmseq_vx_u8mf4_b32(it, 0, vl);

            const int *gptr = graph + (ptrdiff_t)base * (ptrdiff_t)stride + (ptrdiff_t)next_vertex;
            vint32m1_t wv = __riscv_vlse32_v_i32m1(gptr, row_byte_stride, vl);
            vint32m1_t mev = __riscv_vle32_v_i32m1(min_edge + base, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(wv, mev, vl);
            vbool32_t m_upd = __riscv_vmand_mm_b32(m_free, m_lt, vl);

            __riscv_vse32_v_i32m1_m(m_upd, min_edge + base, wv, vl);
            vint32m1_t vp = __riscv_vmv_v_x_i32m1(next_vertex, vl);
            __riscv_vse32_v_i32m1_m(m_upd, parent + base, vp, vl);

            base += (int)vl;
        }
    }

    return total_weight;
}
