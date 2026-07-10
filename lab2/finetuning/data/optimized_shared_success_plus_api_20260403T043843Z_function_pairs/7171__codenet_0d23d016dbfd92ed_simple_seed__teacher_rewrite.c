/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7171
 * Dataset record id: teacher::codenet_0d23d016dbfd92ed_simple_seed::whitelist_strict_v1
 * sample_id: codenet_0d23d016dbfd92ed_simple_seed
 * split: val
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
int fill_pollock_dp(int n, int cmax, const int *restrict pollock, int *restrict dp) {
    int k = 1, j = 1, s = 1, f = 1;
    (void)k;
    (void)s;
    (void)f;
    for (int i = cmax + 1; i <= n; ++i) {
        while (j <= cmax && pollock[j] <= i) {
            ++j;
        }
        int minv = 9;
        for (int c = 1; c < j; ++c) {
            int cand = dp[i - pollock[c]] + 1;
            minv = cand < minv ? cand : minv;
        }
        dp[i] = minv;
    }
    return dp[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_pollock_dp(int n, int cmax, const int *restrict pollock, int *restrict dp)
{
    int k = 1, j = 1, s = 1, f = 1;
    (void)k;
    (void)s;
    (void)f;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vinit9 = __riscv_vmv_v_x_i32m1(9, vlmax);

    for (int i = cmax + 1; i <= n; ++i) {
        while (j <= cmax && pollock[j] <= i) {
            ++j;
        }

        vint32m1_t vmin = vinit9;

        int c = 1;
        int count = j - 1;
        while (count >= (int)vlmax) {
            vuint32m1_t vp = __riscv_vle32_v_u32m1((const uint32_t *)(pollock + c), vlmax);
            vuint32m1_t vi = __riscv_vmv_v_x_u32m1((uint32_t)i, vlmax);
            vuint32m1_t vidx = __riscv_vsub_vv_u32m1(vi, vp, vlmax);
            vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx, 2, vlmax);

            vint32m1_t vdp = __riscv_vluxei32_v_i32m1((const int32_t *)dp, voff, vlmax);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vdp, 1, vlmax);
            vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vlmax);

            c += (int)vlmax;
            count -= (int)vlmax;
        }

        vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit9, vlmax);
        int minv = __riscv_vmv_x_s_i32m1_i32(vred);

        for (; c < j; ++c) {
            int cand = dp[i - pollock[c]] + 1;
            minv = cand < minv ? cand : minv;
        }

        dp[i] = minv;
    }

    return dp[n];
}
