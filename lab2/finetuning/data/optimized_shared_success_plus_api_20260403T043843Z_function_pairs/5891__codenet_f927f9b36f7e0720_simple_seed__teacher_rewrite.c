/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5891
 * Dataset record id: teacher::codenet_f927f9b36f7e0720_simple_seed::grounded_direct_v1
 * sample_id: codenet_f927f9b36f7e0720_simple_seed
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
double prob_majority_heads(const double *p, int n, double *dp)
{
    if (n <= 0) return 0.0;
    for (int i = 0; i < n; ++i) {
        double pi = p[i];
        double qi = 1.0 - pi;
        for (int j = 3000; j >= 0; --j) {
            if (i == 0) {
                if (j == 0) dp[0] = qi;
                else if (j == 1) dp[1] = pi;
                else dp[j] = 0.0;
            } else {
                double prev = (j > 0) ? dp[j - 1] : 0.0;
                dp[j] = dp[j] * qi + prev * pi;
            }
        }
    }
    double ans = 0.0;
    for (int j = n / 2 + 1; j <= 3000; ++j) ans += dp[j];
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double prob_majority_heads(const double *p, int n, double *dp)
{
    if (n <= 0) return 0.0;

    double pi = p[0];
    double qi = 1.0 - pi;

    dp[0] = qi;
    dp[1] = pi;
    for (int j = 2; j <= 3000; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(3001 - j));
        vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(dp + j, vz, vl);
        j += (int)vl;
    }

    for (int i = 1; i < n; ++i) {
        pi = p[i];
        qi = 1.0 - pi;

        int j = 3000;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int k = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + k, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + (k - 1), vl);

            vfloat64m1_t vout = __riscv_vfmul_vf_f64m1(vcur, qi, vl);
            vout = __riscv_vfmacc_vf_f64m1(vout, pi, vprev, vl);

            __riscv_vse64_v_f64m1(dp + k, vout, vl);
            j -= (int)vl;
        }
        dp[0] *= qi;
    }

    int start = n / 2 + 1;
    if (start < 0) start = 0;
    if (start > 3000) return 0.0;

    int remaining = 3001 - start;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)remaining);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int idx = start;
    int rem = remaining;
    while (rem > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)rem);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(dp + idx, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
        idx += (int)vl;
        rem -= (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double ans = 0.0;
    __riscv_vse64_v_f64m1(&ans, vred, 1);
    return ans;
}
