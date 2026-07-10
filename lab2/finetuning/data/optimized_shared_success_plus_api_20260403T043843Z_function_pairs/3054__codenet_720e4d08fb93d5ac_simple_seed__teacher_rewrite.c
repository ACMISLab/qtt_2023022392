/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3054
 * Dataset record id: teacher::codenet_720e4d08fb93d5ac_simple_seed::grounded_direct_v1
 * sample_id: codenet_720e4d08fb93d5ac_simple_seed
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
double majority_prob(const double *h, int n, double *dp) {
    if (n <= 0) return 0.0;
    for (int k = 0; k <= n; ++k) dp[k] = 0.0;
    dp[0] = 1.0;
    double res = 0.0;
    int half = n / 2;
    for (int i = 0; i < n; ++i) {
        double p = h[i];
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        double q = 1.0 - p;
        for (int j = i + 1; j > 0; --j) {
            dp[j] = p * dp[j - 1] + q * dp[j];
            if (i == n - 1 && j > half) res += dp[j];
        }
        dp[0] = q * dp[0];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double majority_prob(const double *h, int n, double *dp)
{
    if (n <= 0) return 0.0;

    for (int k = 0; k <= n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - k));
        vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(dp + k, vz, vl);
        k += (int)vl;
    }
    dp[0] = 1.0;

    int half = n / 2;

    for (int i = 0; i < n; ++i) {
        double p = h[i];
        if (p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        double q = 1.0 - p;

        int j = i + 1;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m1_t v_prev = __riscv_vle64_v_f64m1((const double *)(dp + (start - 1)), vl);
            vfloat64m1_t v_cur  = __riscv_vle64_v_f64m1((const double *)(dp + start), vl);

            vfloat64m1_t v_out = __riscv_vfmul_vf_f64m1(v_cur, q, vl);
            v_out = __riscv_vfmacc_vf_f64m1(v_out, p, v_prev, vl);

            __riscv_vse64_v_f64m1(dp + start, v_out, vl);

            j -= (int)vl;
        }

        dp[0] = q * dp[0];
    }

    double res = 0.0;
    for (int j = half + 1; j <= n; ++j) res += dp[j];
    return res;
}
