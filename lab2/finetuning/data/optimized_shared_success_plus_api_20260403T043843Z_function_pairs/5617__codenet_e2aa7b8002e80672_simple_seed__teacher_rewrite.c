/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5617
 * Dataset record id: teacher::codenet_e2aa7b8002e80672_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2aa7b8002e80672_simple_seed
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
void tetra_min_dp_scalar(const int *restrict tetra, int tetra_len, int max, int inf,
                         int *restrict dp0, int *restrict dp1) {
    for (int i = 0; i <= max; ++i) {
        dp0[i] = inf;
        dp1[i] = inf;
    }

    dp0[0] = 0;
    dp1[0] = 0;

    for (int v = 0; v <= max; ++v) {
        for (int i = 0; i < tetra_len; ++i) {
            int t = tetra[i];
            int next = v + t;
            int in_range = (next >= 0) & (next <= max);
            int idx = in_range ? next : 0;

            int cand0 = dp0[v] + 1;
            int old0 = dp0[idx];
            dp0[idx] = (in_range && cand0 < old0) ? cand0 : old0;

            int cand1 = dp1[v] + 1;
            int old1 = dp1[idx];
            int use1 = in_range & (t & 1);
            dp1[idx] = (use1 && cand1 < old1) ? cand1 : old1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tetra_min_dp_scalar(const int *restrict tetra, int tetra_len, int max, int inf, int *restrict dp0, int *restrict dp1)
{
    if (max >= 0) {
        int32_t *dp0_32 = (int32_t *)dp0;
        int32_t *dp1_32 = (int32_t *)dp1;

        for (int i = 0; i <= max; ) {
            int remaining = max - i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);
            __riscv_vse32_v_i32m1(dp0_32 + i, vinf, vl);
            __riscv_vse32_v_i32m1(dp1_32 + i, vinf, vl);
            i += (int)vl;
        }
    }

    dp0[0] = 0;
    dp1[0] = 0;

    for (int v = 0; v <= max; ++v) {
        int cand0 = dp0[v] + 1;
        int cand1 = dp1[v] + 1;

        const int32_t *tetra_32 = (const int32_t *)tetra;
        int32_t *dp0_32 = (int32_t *)dp0;
        int32_t *dp1_32 = (int32_t *)dp1;

        int i = 0;
        while (i < tetra_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(tetra_len - i));

            vint32m1_t vt = __riscv_vle32_v_i32m1(tetra_32 + i, vl);
            vint32m1_t vnext = __riscv_vadd_vx_i32m1(vt, (int32_t)v, vl);

            vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vnext, 0, vl);
            vbool32_t m_lemax = __riscv_vmsle_vx_i32m1_b32(vnext, (int32_t)max, vl);
            vbool32_t m_in = __riscv_vmand_mm_b32(m_ge0, m_lemax, vl);

            vbool32_t m_not_in = __riscv_vmnot_m_b32(m_in, vl);
            vint32m1_t vidx = __riscv_vmerge_vxm_i32m1(vnext, 0, m_not_in, vl);
            vuint32m1_t voff =
                __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vsll_vx_i32m1(vidx, 2, vl));

            vint32m1_t vold0 = __riscv_vluxei32_v_i32m1((const int32_t *)dp0_32, voff, vl);
            vint32m1_t vnew0 = __riscv_vmin_vx_i32m1(vold0, (int32_t)cand0, vl);
            __riscv_vsuxei32_v_i32m1_m(m_in, dp0_32, voff, vnew0, vl);

            vint32m1_t vodd = __riscv_vand_vx_i32m1(vt, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
            vbool32_t m_use1 = __riscv_vmand_mm_b32(m_in, m_odd, vl);

            vint32m1_t vold1 = __riscv_vluxei32_v_i32m1((const int32_t *)dp1_32, voff, vl);
            vint32m1_t vnew1 = __riscv_vmin_vx_i32m1(vold1, (int32_t)cand1, vl);
            __riscv_vsuxei32_v_i32m1_m(m_use1, dp1_32, voff, vnew1, vl);

            i += (int)vl;
        }
    }
}
