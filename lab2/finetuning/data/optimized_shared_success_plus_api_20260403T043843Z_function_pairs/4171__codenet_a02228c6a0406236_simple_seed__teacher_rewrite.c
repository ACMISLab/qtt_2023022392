/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4171
 * Dataset record id: teacher::codenet_a02228c6a0406236_simple_seed::grounded_direct_v1
 * sample_id: codenet_a02228c6a0406236_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int relax_one_vertex(int popped_dist, int v, const int *to, const int *cost, int edge_count, int *d) {
    int updates = 0;
    if (d[v] < popped_dist) {
        return 0;
    }
    int dv = d[v];
    for (int i = 0; i < edge_count; ++i) {
        int u = to[i];
        int nd = dv + cost[i];
        if (d[u] > nd) {
            d[u] = nd;
            ++updates;
        }
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_one_vertex(int popped_dist, int v, const int *to, const int *cost, int edge_count, int *d)
{
    int updates = 0;
    if (d[v] < popped_dist) {
        return 0;
    }

    int dv = d[v];

    for (int i = 0; i < edge_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(edge_count - i));

        vint32m1_t vu = __riscv_vle32_v_i32m1((const int32_t *)(to + i), vl);
        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost + i), vl);
        vint32m1_t vnd = __riscv_vadd_vx_i32m1(vcost, (int32_t)dv, vl);

        vuint32m1_t voff = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vu), 2, vl);
        vint32m1_t vd = __riscv_vluxei32_v_i32m1((const int32_t *)d, voff, vl);
        vbool32_t m_update = __riscv_vmsgt_vv_i32m1_b32(vd, vnd, vl);
        __riscv_vsuxei32_v_i32m1_m(m_update, (int32_t *)d, voff, vnd, vl);
        updates += (int)__riscv_vcpop_m_b32(m_update, vl);

        i += (int)vl;
    }

    return updates;
}
