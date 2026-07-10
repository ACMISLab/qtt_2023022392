/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4805
 * Dataset record id: teacher::codenet_bb6a2864cff618d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb6a2864cff618d7_simple_seed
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
double prob_majority_success(const double *p, int n, double *dp) {
    if (n <= 0) {
        dp[0] = 1.0;
        return 1.0;
    }
    for (int j = 0; j <= n; ++j) dp[j] = 0.0;
    dp[0] = 1.0;
    int k = (n + 1) / 2;
    double ans = 0.0;
    for (int i = 1; i <= n; ++i) {
        double pj = p[i - 1];
        double q = 1.0 - pj;
        for (int j = i; j >= 1; --j) {
            double v = dp[j] * q + dp[j - 1] * pj;
            dp[j] = v;
            if (i == n && j >= k) ans += v;
        }
        dp[0] = dp[0] * q;
        if (i == n && 0 >= k) ans += dp[0];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_majority_success(const double *p, int n, double *dp)
{
    if (n <= 0) {
        dp[0] = 1.0;
        return 1.0;
    }

    for (int j = 0; j <= n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - j));
        vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(dp + j, vz, vl);
        j += (int)vl;
    }
    dp[0] = 1.0;

    for (int i = 1; i <= n; ++i) {
        double pj = p[i - 1];
        double q = 1.0 - pj;

        int j = i;
        while (j >= 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int start = j - (int)vl + 1;

            vfloat64m1_t vdpj = __riscv_vle64_v_f64m1(dp + start, vl);
            vfloat64m1_t vdpjm1 = __riscv_vle64_v_f64m1(dp + start - 1, vl);

            vfloat64m1_t v1 = __riscv_vfmul_vf_f64m1(vdpj, q, vl);
            vfloat64m1_t v2 = __riscv_vfmul_vf_f64m1(vdpjm1, pj, vl);
            vfloat64m1_t v = __riscv_vfadd_vv_f64m1(v1, v2, vl);

            __riscv_vse64_v_f64m1(dp + start, v, vl);
            j = start - 1;
        }

        dp[0] = dp[0] * q;
    }

    int k = (n + 1) / 2;
    double ans = 0.0;
    for (int j = n; j >= k; --j) ans += dp[j];
    return ans;
}
