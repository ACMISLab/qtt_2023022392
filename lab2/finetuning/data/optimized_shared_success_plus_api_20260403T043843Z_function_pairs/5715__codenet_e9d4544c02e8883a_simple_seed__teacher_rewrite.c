/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5715
 * Dataset record id: teacher::codenet_e9d4544c02e8883a_simple_seed::grounded_direct_v1
 * sample_id: codenet_e9d4544c02e8883a_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(int n, const float *restrict p, double *restrict dp) {
    const int stride = n + 1;

    dp[0 * stride + 0] = 1.0;
    if (n >= 1) dp[0 * stride + 1] = 0.0;

    for (int i = 1; i <= n; ++i) {
        const double pi = (double)p[i - 1];
        const double qi = 1.0 - pi;

        const double *restrict prev = dp + (i - 1) * stride;
        double *restrict row = dp + i * stride;

        row[0] = prev[0] * qi;

        for (int j = 1; j < i; ++j) {
            row[j] = prev[j - 1] * pi + prev[j] * qi;
        }

        row[i] = prev[i - 1] * pi;

        if (i < n) row[i + 1] = 0.0;
    }

    double ans = 0.0;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(int n, const float *restrict p, double *restrict dp)
{
    const int stride = n + 1;

    dp[0 * stride + 0] = 1.0;
    if (n >= 1) dp[0 * stride + 1] = 0.0;

    for (int i = 1; i <= n; ++i) {
        const double pi = (double)p[i - 1];
        const double qi = 1.0 - pi;

        const double *restrict prev = dp + (i - 1) * stride;
        double *restrict row = dp + i * stride;

        row[0] = prev[0] * qi;

        int j = 1;
        while (j < i) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j));
            vfloat64m1_t vprev_jm1 = __riscv_vle64_v_f64m1(prev + (j - 1), vl);
            vfloat64m1_t vprev_j = __riscv_vle64_v_f64m1(prev + j, vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vprev_j, qi, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, pi, vprev_jm1, vl);

            __riscv_vse64_v_f64m1(row + j, vout, vl);
            j += (int)vl;
        }

        row[i] = prev[i - 1] * pi;

        if (i < n) row[i + 1] = 0.0;
    }

    double ans = 0.0;
    return ans;
}
