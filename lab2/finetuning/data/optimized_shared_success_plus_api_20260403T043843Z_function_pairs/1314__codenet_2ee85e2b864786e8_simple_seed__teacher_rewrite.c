/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1314
 * Dataset record id: teacher::codenet_2ee85e2b864786e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_2ee85e2b864786e8_simple_seed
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
double dp_majority_prob(int n, const double *pro, double *dp) {
    int nn = n;
    if (nn < 0) nn = 0;
    dp[0] = 1.0;
    for (int j = 1; j <= nn; ++j) dp[j] = 0.0;

    double res = 0.0;
    int half = nn / 2;

    for (int i = 1; i <= nn; ++i) {
        double p = pro[i - 1];
        double q = 1.0 - p;

        dp[0] = dp[0] * q;
        for (int j = i; j >= 1; --j) {
            dp[j] = dp[j] * q + dp[j - 1] * p;
            res += (double)(i == nn) * (double)(j > half) * dp[j];
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dp_majority_prob(int n, const double *pro, double *dp)
{
    int nn = n;
    if (nn < 0) nn = 0;

    dp[0] = 1.0;
    for (int j = 1; j <= nn; ++j) dp[j] = 0.0;

    for (int i = 1; i <= nn; ++i) {
        double p = pro[i - 1];
        double q = 1.0 - p;

        dp[0] = dp[0] * q;

        int j = i;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int j_low = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1(dp + j_low, vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(dp + j_low - 1, vl);

            vfloat64m1_t vout =
                __riscv_vfmacc_vf_f64m1(__riscv_vfmul_vf_f64m1(vcur, q, vl), p, vprev, vl);
            __riscv_vse64_v_f64m1(dp + j_low, vout, vl);

            j -= (int)vl;
        }
    }

    int half = nn / 2;
    int start = half + 1;
    if (start > nn) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)(nn - start + 1));
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int idx = start;
    int remaining = nn - start + 1;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(dp + idx, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
        idx += (int)vl;
        remaining -= (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
