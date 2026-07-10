/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5231
 * Dataset record id: teacher::codenet_cf2568c9c038a695_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf2568c9c038a695_simple_seed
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
double simple_seed_dp_prob(double *restrict dp, const double *restrict arr, int n)
{
    if (n <= 0) {
        dp[0] = 1.0;
        return 0.0;
    }

    const int stride = n + 1;

    dp[0 * stride + 0] = 1.0;
    dp[0 * stride + 1] = 0.0;

    for (int i = 1; i <= n; i += 1) {
        const double p = arr[i];
        const double q = 1.0 - p;

        const int prev = (i - 1) * stride;
        const int cur = i * stride;

        dp[prev + i] = 0.0;

        for (int j = 0; j <= i; j += 1) {
            const double a = dp[prev + j] * q;
            const double b = (j != 0) ? (dp[prev + (j - 1)] * p) : 0.0;
            dp[cur + j] = a + b;
        }
    }

    double ans = 0.0;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_dp_prob(double *restrict dp, const double *restrict arr, int n)
{
    if (n <= 0) {
        dp[0] = 1.0;
        return 0.0;
    }

    const int stride = n + 1;

    dp[0 * stride + 0] = 1.0;
    dp[0 * stride + 1] = 0.0;

    for (int i = 1; i <= n; i += 1) {
        const double p = arr[i];
        const double q = 1.0 - p;

        const int prev = (i - 1) * stride;
        const int cur = i * stride;
        double *dp_prev = dp + prev;
        double *dp_cur = dp + cur;

        dp_prev[i] = 0.0;

        dp_cur[0] = dp_prev[0] * q;

        for (int j = 1; j <= i; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j + 1));

            vfloat64m1_t v_prev_j = __riscv_vle64_v_f64m1(dp_prev + j, vl);
            vfloat64m1_t v_prev_jm1 = __riscv_vle64_v_f64m1(dp_prev + (j - 1), vl);

            vfloat64m1_t v_a = __riscv_vfmul_vf_f64m1(v_prev_j, q, vl);
            vfloat64m1_t v_b = __riscv_vfmul_vf_f64m1(v_prev_jm1, p, vl);
            vfloat64m1_t v_sum = __riscv_vfadd_vv_f64m1(v_a, v_b, vl);

            __riscv_vse64_v_f64m1(dp_cur + j, v_sum, vl);

            j += (int)vl;
        }
    }

    double ans = 0.0;
    return ans;
}
