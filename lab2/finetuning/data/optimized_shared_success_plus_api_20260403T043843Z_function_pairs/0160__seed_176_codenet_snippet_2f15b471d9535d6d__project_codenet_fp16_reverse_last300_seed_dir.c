/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0160
 * Dataset record id: seed_176_codenet_snippet_2f15b471d9535d6d
 * sample_id: seed_176_codenet_snippet_2f15b471d9535d6d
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
float seed_fn_176_codenet_snip(const _Float16 *restrict p, int n, float *restrict dp) {
    int cols = n + 1;
    for (int i = 0; i < cols * cols; ++i) {
        dp[i] = 0.0f;
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)p[i - 1];
        dp[i * cols] = dp[(i - 1) * cols] * (1.0f - pi);
    }
    for (int i = 1; i <= n; ++i) {
        float pi = (float)p[i - 1];
        float qi = 1.0f - pi;
        int row = i * cols;
        int prev = (i - 1) * cols;
        for (int j = 1; j <= i; ++j) {
            dp[row + j] = dp[prev + j - 1] * pi + dp[prev + j] * qi;
        }
    }
    float ans = 0.0f;
    for (int j = n / 2 + 1; j <= n; ++j) {
        ans += dp[n * cols + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_176_codenet_snip(const _Float16 *restrict p, int n, float *restrict dp) {
    int cols = n + 1;

    const size_t vlmax = __riscv_vsetvlmax_e32m8();
    vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    int total = cols * cols;
    float *ptr = dp;
    for (int remaining = total; remaining > 0;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
        __riscv_vse32_v_f32m8(ptr, vzero, vl);
        ptr += vl;
        remaining -= (int)vl;
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)p[i - 1];
        dp[i * cols] = dp[(i - 1) * cols] * (1.0f - pi);
    }
    for (int i = 1; i <= n; ++i) {
        float pi = (float)p[i - 1];
        float qi = 1.0f - pi;
        float *dp_row = dp + i * cols;
        float *dp_prev = dp + (i - 1) * cols;

        for (int j = 1, remaining = i; remaining > 0;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vfloat32m8_t v_prev_jm1 = __riscv_vle32_v_f32m8(dp_prev + (j - 1), vl);
            vfloat32m8_t v_prev_j = __riscv_vle32_v_f32m8(dp_prev + j, vl);
            vfloat32m8_t v1 = __riscv_vfmul_vf_f32m8(v_prev_jm1, pi, vl);
            vfloat32m8_t v2 = __riscv_vfmul_vf_f32m8(v_prev_j, qi, vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(v1, v2, vl);
            __riscv_vse32_v_f32m8(dp_row + j, vres, vl);
            j += (int)vl;
            remaining -= (int)vl;
        }
    }

    int start = n / 2 + 1;
    int len = n - start + 1;
    if (len <= 0) {
        return 0.0f;
    }

    const float *rowp = dp + n * cols + start;
    vfloat32m8_t vacc = vzero;
    for (int offset = 0, remaining = len; remaining > 0;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(rowp + offset, vl);
        vacc = __riscv_vfadd_vv_f32m8(vacc, v, vl);
        offset += (int)vl;
        remaining -= (int)vl;
    }
    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vacc, vinit, vlmax);
    float ans = __riscv_vfmv_f_s_f32m1_f32(vred);
    return ans;
}
