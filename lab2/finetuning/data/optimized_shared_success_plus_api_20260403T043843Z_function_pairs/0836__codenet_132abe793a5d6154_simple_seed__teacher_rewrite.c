/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0836
 * Dataset record id: teacher::codenet_132abe793a5d6154_simple_seed::grounded_direct_v1
 * sample_id: codenet_132abe793a5d6154_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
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
void relax_edges_min_cost_fp(int m, const int *to, const double *edge_cost, double base_cost, double *dp, int *relaxed_count) {
    int count = 0;
    for (int i = 0; i < m; ++i) {
        int v = to[i];
        double old = dp[v];
        double cand = base_cost + edge_cost[i];
        int better = (cand < old);
        dp[v] = better ? cand : old;
        count += better;
    }
    if (relaxed_count) *relaxed_count = count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_edges_min_cost_fp(int m, const int *to, const double *edge_cost, double base_cost, double *dp, int *relaxed_count)
{
    int count = 0;

    for (int i = 0; i < m; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - i));

        vuint32mf2_t vidx = __riscv_vle32_v_u32mf2((const uint32_t *)(to + i), vl);
        vuint32mf2_t voff = __riscv_vsll_vx_u32mf2(vidx, 3, vl);

        vfloat64m1_t vold = __riscv_vluxei32_v_f64m1((const double *)dp, voff, vl);
        vfloat64m1_t vcand = __riscv_vfadd_vf_f64m1(__riscv_vle64_v_f64m1(edge_cost + i, vl), base_cost, vl);

        vbool64_t better = __riscv_vmflt_vv_f64m1_b64(vcand, vold, vl);
        __riscv_vsuxei32_v_f64m1_m(better, dp, voff, vcand, vl);

        count += (int)__riscv_vcpop_m_b64(better, vl);
        i += (int)vl;
    }

    if (relaxed_count) {
        *relaxed_count = count;
    }
}
