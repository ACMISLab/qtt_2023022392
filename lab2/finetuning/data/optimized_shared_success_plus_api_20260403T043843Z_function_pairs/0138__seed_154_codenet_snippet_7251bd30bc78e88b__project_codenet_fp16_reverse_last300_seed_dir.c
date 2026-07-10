/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0138
 * Dataset record id: seed_154_codenet_snippet_7251bd30bc78e88b
 * sample_id: seed_154_codenet_snippet_7251bd30bc78e88b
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
float seed_fn_154_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    int w = n + 1;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        dp[i * w] = (1.0f - pi) * dp[(i - 1) * w];
    }
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        float qi = 1.0f - pi;
        for (int j = 1; j <= n; ++j) {
            float left_up = dp[(i - 1) * w + (j - 1)];
            float up = dp[(i - 1) * w + j];
            dp[i * w + j] = pi * left_up + qi * up;
        }
    }
    float sum = 0.0f;
    for (int i = n / 2 + 1; i <= n; ++i) {
        sum += dp[n * w + i];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_154_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    const size_t w = (size_t)n + 1;

    for (size_t i = 1; i < w; ++i) {
        const float pi = (float)arr[i - 1];
        dp[i * w] = (1.0f - pi) * dp[(i - 1) * w];
    }

    for (size_t i = 1; i < w; ++i) {
        const float pi = (float)arr[i - 1];
        const float qi = 1.0f - pi;

        float *restrict cur = dp + i * w;
        const float *restrict prev = dp + (i - 1) * w;

        size_t j = 1;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m8(w - j);
            vfloat32m8_t vup = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t vleft = __riscv_vle32_v_f32m8(prev + j - 1, vl);
            vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vup, qi, vl);
            vout = __riscv_vfmacc_vf_f32m8(vout, pi, vleft, vl);
            __riscv_vse32_v_f32m8(cur + j, vout, vl);
            j += vl;
        }
    }

    float sum = 0.0f;
    const int start = n / 2 + 1;
    if (start <= n) {
        const float *restrict row = dp + (size_t)n * w;
        const size_t len = (size_t)n - (size_t)start + 1;

        size_t vlmax = __riscv_vsetvl_e32m8(len);
        vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        size_t pos = 0;
        while (pos < len) {
            size_t vl = __riscv_vsetvl_e32m8(len - pos);
            vfloat32m8_t v = __riscv_vle32_v_f32m8(row + (size_t)start + pos, vl);
            vacc = __riscv_vfadd_vv_f32m8(vacc, v, vl);
            pos += vl;
        }

        (void)__riscv_vsetvl_e32m1(1);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        size_t vlred = __riscv_vsetvl_e32m8(vlmax);
        vfloat32m1_t vres = __riscv_vfredosum_vs_f32m8_f32m1(vacc, vzero, vlred);
        sum = __riscv_vfmv_f_s_f32m1_f32(vres);
    }

    return sum;
}
