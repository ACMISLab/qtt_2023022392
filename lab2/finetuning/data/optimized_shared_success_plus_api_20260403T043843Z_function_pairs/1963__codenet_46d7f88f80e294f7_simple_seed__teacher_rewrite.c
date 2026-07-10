/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1963
 * Dataset record id: teacher::codenet_46d7f88f80e294f7_simple_seed::grounded_direct_v1
 * sample_id: codenet_46d7f88f80e294f7_simple_seed
 * split: train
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
void relax_neighbors(int v, int popped_dist, const int *to, const int *cost, int edge_count, int *d) {
    if (d[v] < popped_dist) return;
    for (int i = 0; i < edge_count; i++) {
        int nv = to[i];
        int nd = d[v] + cost[i];
        if (d[nv] > nd) d[nv] = nd;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_neighbors(int v, int popped_dist, const int *to, const int *cost, int edge_count, int *d)
{
    if (d[v] < popped_dist) return;

    int dv = d[v];
    int i = 0;

    while (i < edge_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(edge_count - i));

        vint32m1_t vnv = __riscv_vle32_v_i32m1((const int32_t *)(to + i), vl);
        vbool32_t m_self = __riscv_vmseq_vx_i32m1_b32(vnv, v, vl);
        if (__riscv_vfirst_m_b32(m_self, vl) >= 0) {
            for (size_t j = 0; j < vl; j++) {
                int nv = to[i + (int)j];
                int nd = dv + cost[i + (int)j];
                if (d[nv] > nd) {
                    d[nv] = nd;
                    if (nv == v) dv = nd;
                }
            }
            i += (int)vl;
            continue;
        }

        vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost + i), vl);
        vint32m1_t vnd = __riscv_vadd_vx_i32m1(vcost, (int32_t)dv, vl);

        vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vnv);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vidx, (uint32_t)sizeof(int32_t), vl);

        vint32m1_t vdcur = __riscv_vluxei32_v_i32m1((const int32_t *)d, voff, vl);
        vbool32_t m_upd = __riscv_vmsgt_vv_i32m1_b32(vdcur, vnd, vl);
        __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)d, voff, vnd, vl);

        i += (int)vl;
    }
}
