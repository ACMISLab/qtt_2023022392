/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4949
 * Dataset record id: teacher::codenet_c18c3fb2543d44a1_simple_seed::grounded_direct_v1
 * sample_id: codenet_c18c3fb2543d44a1_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void codenet_simple_seed_fp_v1(double *restrict dp, const double *restrict h, int n)
{
    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) dp[j] = 0.0;

    for (int i = 1; i <= n; ++i) {
        const double hi = h[i - 1];
        const double om = 1.0 - hi;

        for (int j = i; j >= 1; --j) {
            dp[j] = (hi * dp[j - 1]) + (om * dp[j]);
        }
        dp[0] = om * dp[0];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(double *restrict dp, const double *restrict h, int n)
{
    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) {
        dp[j] = 0.0;
    }

    for (int i = 1; i <= n; ++i) {
        const double hi = h[i - 1];
        const double om = 1.0 - hi;

        int j = i;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + (start - 1), vl);
            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + start, vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vcur, om, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, hi, vprev, vl);

            __riscv_vse64_v_f64m1(dp + start, vout, vl);
            j = start - 1;
        }

        dp[0] = om * dp[0];
    }
}
