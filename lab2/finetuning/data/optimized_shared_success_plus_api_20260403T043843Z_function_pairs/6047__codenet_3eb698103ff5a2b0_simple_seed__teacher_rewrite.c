/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6047
 * Dataset record id: teacher::codenet_3eb698103ff5a2b0_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3eb698103ff5a2b0_simple_seed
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
void codenet_simple_seed_fp_v1(int n, const float *restrict pro, double *restrict dp, double *restrict out_res)
{
    if (n < 0) n = 0;

    const int stride = n + 1;

    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) {
        dp[j] = 0.0;
    }

    for (int i = 1; i <= n; ++i) {
        const double p = (double)pro[i - 1];
        const double q = 1.0 - p;

        const double *restrict prev = dp + (size_t)(i - 1) * (size_t)stride;
        double *restrict cur = dp + (size_t)i * (size_t)stride;

        cur[0] = prev[0] * q;
        for (int j = 1; j <= i; ++j) {
            cur[j] = prev[j] * q + prev[j - 1] * p;
        }
    }

    {
        double res = 0.0;
        if (out_res) *out_res = res;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(int n, const float *restrict pro, double *restrict dp, double *restrict out_res)
{
    if (n < 0) n = 0;

    const int stride = n + 1;

    dp[0] = 1.0;
    for (int j = 1; j <= n; ++j) {
        dp[j] = 0.0;
    }

    for (int i = 1; i <= n; ++i) {
        const double p = (double)pro[i - 1];
        const double q = 1.0 - p;

        const double *restrict prev = dp + (size_t)(i - 1) * (size_t)stride;
        double *restrict cur = dp + (size_t)i * (size_t)stride;

        cur[0] = prev[0] * q;

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j + 1));
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1(prev + j, vl);
            vfloat64m1_t vprevm1 = __riscv_vle64_v_f64m1(prev + (j - 1), vl);
            vfloat64m1_t vtmp = __riscv_vfmul_vf_f64m1(vprev, q, vl);
            vfloat64m1_t vout = __riscv_vfmacc_vf_f64m1(vtmp, p, vprevm1, vl);
            __riscv_vse64_v_f64m1(cur + j, vout, vl);
            j += (int)vl;
        }
    }

    {
        double res = 0.0;
        if (out_res) *out_res = res;
    }
}
