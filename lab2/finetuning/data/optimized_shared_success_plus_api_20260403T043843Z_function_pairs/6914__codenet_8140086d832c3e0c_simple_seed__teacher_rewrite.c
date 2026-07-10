/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6914
 * Dataset record id: teacher::codenet_8140086d832c3e0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_8140086d832c3e0c_simple_seed
 * split: val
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
double prob_majority_success(const double *p, int n, double *dp) {
    if (n <= 0) return 0.0;
    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) dp[j] = 0.0;
    int half = n / 2;
    double sum = 0.0;
    for (int i = 1; i <= n; ++i) {
        double pi = p[i - 1];
        for (int j = i; j >= 1; --j) {
            dp[j] = dp[j] * (1.0 - pi) + dp[j - 1] * pi;
            if (i == n && j > half) sum += dp[j];
        }
        dp[0] = dp[0] * (1.0 - pi);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_majority_success(const double *p, int n, double *dp)
{
    if (n <= 0) return 0.0;

    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) dp[j] = 0.0;

    for (int i = 1; i <= n; ++i) {
        double pi = p[i - 1];
        double one_minus_pi = 1.0 - pi;

        int j = i;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m4((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m4_t vcur = __riscv_vle64_v_f64m4(dp + start, vl);
            vfloat64m4_t vprev = __riscv_vle64_v_f64m4(dp + start - 1, vl);

            vfloat64m4_t vout = __riscv_vfmul_vf_f64m4(vcur, one_minus_pi, vl);
            vout = __riscv_vfmacc_vf_f64m4(vout, pi, vprev, vl);

            __riscv_vse64_v_f64m4(dp + start, vout, vl);

            j = start - 1;
        }

        dp[0] = dp[0] * one_minus_pi;
    }

    int half = n / 2;
    double sum = 0.0;
    for (int j = half + 1; j <= n; ++j) sum += dp[j];
    return sum;
}
