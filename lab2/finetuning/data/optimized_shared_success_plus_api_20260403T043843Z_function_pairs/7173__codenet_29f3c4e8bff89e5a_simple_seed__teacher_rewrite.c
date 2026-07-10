/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7173
 * Dataset record id: teacher::codenet_29f3c4e8bff89e5a_simple_seed::whitelist_strict_v1
 * sample_id: codenet_29f3c4e8bff89e5a_simple_seed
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
double prob_majority_success(int n, const double *p, double *dp) {
    if (n <= 0) return 1.0;
    int target = (n + 1) / 2;
    dp[0] = 1.0;
    double ans = 0.0;

    for (int i = 0; i < n; ++i) {
        double pi = p[i];
        double qi = 1.0 - pi;

        dp[i + 1] = 0.0;
        for (int j = i + 1; j >= 1; --j) {
            dp[j] = dp[j - 1] * pi + dp[j] * qi;
            if (i == n - 1 && j >= target) ans += dp[j];
        }
        dp[0] = dp[0] * qi;
        if (i == n - 1 && target == 0) ans += dp[0];
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_majority_success(int n, const double *p, double *dp)
{
    if (n <= 0) return 1.0;

    int target = (n + 1) / 2;

    dp[0] = 1.0;
    for (int k = 1; k <= n; ++k) dp[k] = 0.0;

    for (int i = 0; i < n; ++i) {
        double pi = p[i];
        double qi = 1.0 - pi;

        dp[i + 1] = 0.0;

        int j = i + 1;
        while (j >= 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int base = j - (int)vl + 1;

            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + (base - 1), vl);
            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + base, vl);

            vfloat64m1_t t1 = __riscv_vfmul_vf_f64m1(vprev, pi, vl);
            vfloat64m1_t t2 = __riscv_vfmul_vf_f64m1(vcur, qi, vl);
            vfloat64m1_t vout = __riscv_vfadd_vv_f64m1(t1, t2, vl);

            __riscv_vse64_v_f64m1(dp + base, vout, vl);
            j -= (int)vl;
        }

        dp[0] = dp[0] * qi;
    }

    if (target <= 0) return dp[0];

    double ans = 0.0;
    int len = n - target + 1;
    if (len <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    const double *ptr = dp + target;
    int remaining = len;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(ptr, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
        ptr += vl;
        remaining -= (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    ans = __riscv_vfmv_f_s_f64m1_f64(vred);
    return ans;
}
