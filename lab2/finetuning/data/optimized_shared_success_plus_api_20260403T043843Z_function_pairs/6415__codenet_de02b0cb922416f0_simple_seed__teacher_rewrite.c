/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6415
 * Dataset record id: teacher::codenet_de02b0cb922416f0_simple_seed::skeleton_first_v1
 * sample_id: codenet_de02b0cb922416f0_simple_seed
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
void codenet_simple_seed_fp_v1(int n, const double *restrict a, double *restrict dp) {
    int stride = n + 1;
    long long total = (long long)stride * (long long)stride;

    for (long long k = 0; k < total; ++k) dp[k] = 0.0;

    dp[0] = 1.0;

    for (int i = 1; i <= n; ++i) {
        double ai = a[i];
        double inv = 1.0 - ai;

        dp[(long long)i * stride + 0] = dp[(long long)(i - 1) * stride + 0] * inv;

        for (int j = 1; j <= i; ++j) {
            double prev_same = dp[(long long)(i - 1) * stride + j];
            double prev_left = dp[(long long)(i - 1) * stride + (j - 1)];
            dp[(long long)i * stride + j] = prev_same * inv + prev_left * ai;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(int n, const double *restrict a, double *restrict dp)
{
    int stride = n + 1;
    long long total = (long long)stride * (long long)stride;

    long long k = 0;
    while (k < total) {
        unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)(total - k));
        vfloat64m1_t vz = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(dp + k, vz, vl);
        k += (long long)vl;
    }

    dp[0] = 1.0;

    for (int i = 1; i <= n; ++i) {
        double ai = a[i];
        double inv = 1.0 - ai;

        long long prev_base = (long long)(i - 1) * (long long)stride;
        long long cur_base = (long long)i * (long long)stride;

        const double *prev_row = dp + prev_base;
        double *cur_row = dp + cur_base;

        cur_row[0] = prev_row[0] * inv;

        int j = 1;
        while (j <= i) {
            int remaining = i - j + 1;
            unsigned long vl = __riscv_vsetvl_e64m1((unsigned long)remaining);

            vfloat64m1_t prev_same = __riscv_vle64_v_f64m1(prev_row + j, vl);
            vfloat64m1_t prev_left = __riscv_vle64_v_f64m1(prev_row + (j - 1), vl);

            vfloat64m1_t t0 = __riscv_vfmul_vf_f64m1(prev_same, inv, vl);
            vfloat64m1_t t1 = __riscv_vfmul_vf_f64m1(prev_left, ai, vl);
            vfloat64m1_t out = __riscv_vfadd_vv_f64m1(t0, t1, vl);

            __riscv_vse64_v_f64m1(cur_row + j, out, vl);
            j += (int)vl;
        }
    }
}
