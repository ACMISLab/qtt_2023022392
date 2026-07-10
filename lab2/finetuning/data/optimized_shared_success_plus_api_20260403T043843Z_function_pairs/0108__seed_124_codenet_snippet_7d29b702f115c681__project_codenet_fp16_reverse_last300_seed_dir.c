/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0108
 * Dataset record id: seed_124_codenet_snippet_7d29b702f115c681
 * sample_id: seed_124_codenet_snippet_7d29b702f115c681
 * split: train
 * source: project_codenet_fp16_reverse_last300_seed_dir
 * source_origin: project_codenet_cpp1000_fp16acc32_seed_files_reverse_last300
 * profile_bucket: 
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
float seed_fn_124_codenet_snip(const _Float16 *restrict v, float *restrict dp, int n) {
    int cols = n + 1;
    for (int i = 0; i <= n; i++) {
        for (int j = 0; j <= n; j++) {
            dp[i * cols + j] = 0.0f;
        }
    }
    dp[0] = 1.0f;
    for (int i = 1; i < n + 1; ++i) {
        float pi = (float)v[i - 1];
        for (int j = 0; j < n + 1; ++j) {
            if (j) {
                dp[i * cols + j] = dp[(i - 1) * cols + (j - 1)] * pi;
            }
            dp[i * cols + j] += dp[(i - 1) * cols + j] * (1.0f - pi);
        }
    }
    float ans = 0.0f;
    for (int j = 0; j < n + 1; ++j) {
        ans += dp[n * cols + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_124_codenet_snip(const _Float16 *restrict v, float *restrict dp, int n) {
    int cols = n + 1;
    if (n < 0) {
        dp[0] = 1.0f;
        return 0.0f;
    }

    const size_t n1 = (size_t)n + 1;
    const size_t total = n1 * (size_t)cols;

    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m4(total - idx);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(dp + idx, z, vl);
        idx += vl;
    }

    dp[0] = 1.0f;
    for (int i = 1; i < n + 1; ++i) {
        const float pi = (float)v[i - 1];
        const float qi = 1.0f - pi;

        float *restrict row = dp + (size_t)i * (size_t)cols;
        const float *restrict prev = dp + (size_t)(i - 1) * (size_t)cols;

        size_t j = 0;
        while (j < n1) {
            size_t vl = __riscv_vsetvl_e32m4(n1 - j);

            vfloat32m4_t prev_v = __riscv_vle32_v_f32m4(prev + j, vl);
            vfloat32m4_t left = __riscv_vfmul_vf_f32m4(prev_v, qi, vl);

            vfloat32m4_t prev_m1;
            if (j == 0) {
                vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                prev_m1 = __riscv_vslideup_vx_f32m4(vzero, prev_v, 1, vl);
            } else {
                prev_m1 = __riscv_vle32_v_f32m4(prev + j - 1, vl);
            }
            vfloat32m4_t right = __riscv_vfmul_vf_f32m4(prev_m1, pi, vl);

            __riscv_vse32_v_f32m4(row + j, __riscv_vfadd_vv_f32m4(left, right, vl), vl);
            j += vl;
        }
    }

    const float *restrict last_row = dp + (size_t)n * (size_t)cols;
    size_t vlmax = __riscv_vsetvl_e32m4(n1);
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

    size_t j = 0;
    while (j < n1) {
        size_t vl = __riscv_vsetvl_e32m4(n1 - j);
        vfloat32m4_t x = __riscv_vle32_v_f32m4(last_row + j, vl);
        acc = __riscv_vfadd_vv_f32m4(acc, x, vl);
        j += vl;
    }

    (void)__riscv_vsetvl_e32m4(vlmax);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m4_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}
