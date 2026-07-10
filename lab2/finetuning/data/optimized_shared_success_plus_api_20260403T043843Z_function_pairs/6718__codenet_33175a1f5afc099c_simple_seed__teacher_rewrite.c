/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6718
 * Dataset record id: teacher::codenet_33175a1f5afc099c_simple_seed::grounded_direct_v1
 * sample_id: codenet_33175a1f5afc099c_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void relax_edges_simple(int to, int cost, const int *edges, int edge_count, int *row_s, int *col_s) {
    row_s[to] = cost;
    for (int i = 0; i < edge_count; i++) {
        int v = edges[2 * i];
        int w = edges[2 * i + 1];
        int new_cost = cost + w;
        if (row_s[v] > new_cost) {
            row_s[v] = new_cost;
            col_s[v] = new_cost;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_edges_simple(int to, int cost, const int *edges, int edge_count, int *row_s, int *col_s)
{
    row_s[to] = cost;

    const int32_t *e = (const int32_t *)edges;
    int i = 0;
    while (i < edge_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(edge_count - i));
        ptrdiff_t stride = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(int32_t));

        vuint32m1_t vv = __riscv_vlse32_v_u32m1((const uint32_t *)e + (ptrdiff_t)(2 * i), stride, vl);
        vint32m1_t vw = __riscv_vlse32_v_i32m1(e + (ptrdiff_t)(2 * i + 1), stride, vl);
        vint32m1_t vnew = __riscv_vadd_vx_i32m1(vw, (int32_t)cost, vl);
        vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vv, (uint32_t)sizeof(int32_t), vl);

        vint32m1_t vold = __riscv_vloxei32_v_i32m1((const int32_t *)row_s, vidx, vl);
        vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(vold, vnew, vl);
        __riscv_vsoxei32_v_i32m1_m(m, (int32_t *)row_s, vidx, vnew, vl);
        __riscv_vsoxei32_v_i32m1_m(m, (int32_t *)col_s, vidx, vnew, vl);

        i += (int)vl;
    }
}
