/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0671
 * Dataset record id: teacher::codenet_06f9ab9762a94dcb_simple_seed::grounded_direct_v1
 * sample_id: codenet_06f9ab9762a94dcb_simple_seed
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
double prob_majority_heads(double *dp, const double *p, int n) {
    int stride = n + 1;
    if (n <= 0) return 0.0;
    dp[1 * stride + 1] = p[1];
    dp[1 * stride + 0] = 1.0 - p[1];
    for (int i = 2; i <= n; ++i) {
        double pi = p[i];
        double q = 1.0 - pi;
        dp[i * stride + 0] = dp[(i - 1) * stride + 0] * q;
        for (int j = 1; j <= i; ++j) {
            double a = (j <= i - 1) ? dp[(i - 1) * stride + j] : 0.0;
            double b = dp[(i - 1) * stride + (j - 1)];
            dp[i * stride + j] = a * q + b * pi;
        }
    }
    double ans = 0.0;
    for (int j = (n + 1) / 2; j <= n; ++j) ans += dp[n * stride + j];
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_majority_heads(double *dp, const double *p, int n)
{
    int stride = n + 1;
    if (n <= 0) return 0.0;

    {
        double p1 = p[1];
        dp[1 * stride + 1] = p1;
        dp[1 * stride + 0] = 1.0 - p1;
    }

    for (int i = 2; i <= n; ++i) {
        const double pi = p[i];
        const double q = 1.0 - pi;

        const double *prev = dp + (i - 1) * stride;
        double *cur = dp + i * stride;

        cur[0] = prev[0] * q;

        int j = 1;
        while (j <= i - 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(prev + j, vl);
            vfloat64m1_t vb = __riscv_vle64_v_f64m1(prev + (j - 1), vl);
            vfloat64m1_t vs = __riscv_vfmul_vf_f64m1(vb, (double)pi, vl);
            vs = __riscv_vfmacc_vf_f64m1(vs, (double)q, va, vl);
            __riscv_vse64_v_f64m1(cur + j, vs, vl);
            j += (int)vl;
        }

        cur[i] = prev[i - 1] * pi;
    }

    double ans = 0.0;
    int start = (n + 1) / 2;
    size_t total = (size_t)(n - start + 1);
    if (total) {
        const double *row = dp + n * stride + start;
        size_t vlmax = __riscv_vsetvl_e64m1(total);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        size_t idx = 0;
        for (; idx + vlmax <= total; idx += vlmax) {
            vfloat64m1_t v = __riscv_vle64_v_f64m1(row + idx, vlmax);
            vsum = __riscv_vfadd_vv_f64m1(vsum, v, vlmax);
        }
        size_t rem = total - idx;
        if (rem) {
            size_t vl = __riscv_vsetvl_e64m1(rem);
            vfloat64m1_t v = __riscv_vle64_v_f64m1(row + idx, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
        }

        __riscv_vsetvl_e64m1(vlmax);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        __riscv_vse64_v_f64m1(&ans, vred, 1);
    }
    return ans;
}
