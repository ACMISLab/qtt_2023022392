/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5148
 * Dataset record id: teacher::codenet_cb3a5a0264c3ec89_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb3a5a0264c3ec89_simple_seed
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
double simple_seed(const double *P, int n, double *dp) {
    if (!P || !dp || n <= 0) return 0.0;

    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) dp[j] = 0.0;

    double ans = 0.0;
    for (int i = 0; i < n; ++i) {
        double p = P[i];
        double q = 1.0 - p;
        ans += p;

        for (int j = i + 1; j > 0; --j) {
            dp[j] = p * dp[j - 1] + q * dp[j];
        }
        dp[0] = q * dp[0];
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *P, int n, double *dp)
{
    if (!P || !dp || n <= 0) return 0.0;

    dp[0] = 1.0;
    for (int j = 1; j <= n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j + 1));
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(dp + j, vzero, vl);
        j += (int)vl;
    }

    double ans = 0.0;
    for (int i = 0; i < n; ++i) {
        double p = P[i];
        double q = 1.0 - p;
        ans += p;

        int j = i + 1;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + start, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + start - 1, vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vprev, p, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, q, vcur, vl);

            __riscv_vse64_v_f64m1(dp + start, vout, vl);

            j -= (int)vl;
        }

        dp[0] = q * dp[0];
    }

    return ans;
}
