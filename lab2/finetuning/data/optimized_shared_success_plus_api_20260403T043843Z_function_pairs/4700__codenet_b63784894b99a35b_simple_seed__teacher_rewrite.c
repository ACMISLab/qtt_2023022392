/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4700
 * Dataset record id: teacher::codenet_b63784894b99a35b_simple_seed::grounded_direct_v1
 * sample_id: codenet_b63784894b99a35b_simple_seed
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
void coin_heads_dp_double(const double *h, int n, double *dp) {
    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) dp[j] = 0.0;

    for (int i = 0; i < n; ++i) {
        double p = h[i];
        double q = 1.0 - p;
        for (int j = i + 1; j >= 1; --j) {
            dp[j] = p * dp[j - 1] + q * dp[j];
        }
        dp[0] = q * dp[0];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void coin_heads_dp_double(const double *h, int n, double *dp)
{
    dp[0] = 1.0;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int j = 1;
        while (j <= n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - j));
            __riscv_vse64_v_f64m1(dp + j, vzero, vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < n; ++i) {
        double p = h[i];
        double q = 1.0 - p;

        int j = i + 1;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + start, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + start - 1, vl);

            vfloat64m1_t vp = __riscv_vfmul_vf_f64m1(vprev, p, vl);
            vfloat64m1_t vq = __riscv_vfmul_vf_f64m1(vcur, q, vl);
            vfloat64m1_t vout = __riscv_vfadd_vv_f64m1(vp, vq, vl);

            __riscv_vse64_v_f64m1(dp + start, vout, vl);

            j = start - 1;
        }

        dp[0] = q * dp[0];
    }
}
