/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2265
 * Dataset record id: teacher::codenet_51f20d6bb1e3440c_simple_seed::grounded_direct_v1
 * sample_id: codenet_51f20d6bb1e3440c_simple_seed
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
double simple_seed(const double *arr, int n, double *dp)
{
    if (n <= 0) {
        dp[0] = 1.0;
        return 0.0;
    }

    for (int j = 0; j <= n; ++j) dp[j] = (j == 0) ? 1.0 : 0.0;

    const int half = n / 2;
    double sum = 0.0;

    for (int i = 0; i < n; ++i) {
        const double a = arr[i];
        const double b = 1.0 - a;
        const double last_factor = (i == n - 1) ? 1.0 : 0.0;
        int top = i + 1;
        if (top > n) top = n;

        for (int j = top; j >= 1; --j) {
            dp[j] = a * dp[j - 1] + b * dp[j];
            sum += last_factor * (double)(j > half) * dp[j];
        }
        dp[0] = b * dp[0];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *arr, int n, double *dp)
{
    if (n <= 0) {
        dp[0] = 1.0;
        return 0.0;
    }

    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) dp[j] = 0.0;

    for (int i = 0; i < n; ++i) {
        const double a = arr[i];
        const double b = 1.0 - a;

        int top = i + 1;
        if (top > n) top = n;

        int j = top;
        while (j >= 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + start, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + start - 1, vl);

            vfloat64m1_t vtmp = __riscv_vfmul_vf_f64m1(vcur, b, vl);
            vfloat64m1_t vout = __riscv_vfmacc_vf_f64m1(vtmp, a, vprev, vl);

            __riscv_vse64_v_f64m1(dp + start, vout, vl);
            j = start - 1;
        }

        dp[0] = b * dp[0];
    }

    const int half = n / 2;
    double sum = 0.0;
    for (int j = half + 1; j <= n; ++j) {
        sum += dp[j];
    }
    return sum;
}
