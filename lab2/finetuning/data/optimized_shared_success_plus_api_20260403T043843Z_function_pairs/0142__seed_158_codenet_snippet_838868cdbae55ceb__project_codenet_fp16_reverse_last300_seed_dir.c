/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0142
 * Dataset record id: seed_158_codenet_snippet_838868cdbae55ceb
 * sample_id: seed_158_codenet_snippet_838868cdbae55ceb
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
float seed_fn_158_codenet_snip(int n, const _Float16 *restrict P, float *restrict dp) {
    int w = n + 1;
    if (n <= 0) {
        return 0.0f;
    }
    float p0 = (float)P[0];
    dp[0] = 1.0f - p0;
    dp[1] = p0;
    for (int i = 1; i < n; ++i) {
        float pi = (float)P[i];
        float qi = 1.0f - pi;
        dp[i * w] = qi * dp[(i - 1) * w];
        for (int j = 1; j <= i + 1; ++j) {
            float from_head = pi * dp[(i - 1) * w + (j - 1)];
            float from_tail = qi * dp[(i - 1) * w + j];
            dp[i * w + j] = from_head + from_tail;
        }
    }
    float ans = 0.0f;
    for (int j = n / 2 + 1; j <= n; ++j) {
        ans += dp[(n - 1) * w + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_158_codenet_snip(int n, const _Float16 *restrict P,
                               float *restrict dp) {
    int w = n + 1;
    if (n <= 0) {
        return 0.0f;
    }
    float p0 = (float)P[0];
    dp[0] = 1.0f - p0;
    dp[1] = p0;

    float *prev = dp;
    for (int i = 1; i < n; ++i) {
        float *curr = dp + (size_t)i * (size_t)w;
        float pi = (float)P[i];
        float qi = 1.0f - pi;

        curr[0] = qi * prev[0];

        size_t j = 1;
        size_t remaining = (size_t)(i + 1);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vfloat32m8_t v_prev_jm1 = __riscv_vle32_v_f32m8(prev + (j - 1), vl);
            vfloat32m8_t v_prev_j = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t v_head = __riscv_vfmul_vf_f32m8(v_prev_jm1, pi, vl);
            vfloat32m8_t v_tail = __riscv_vfmul_vf_f32m8(v_prev_j, qi, vl);
            vfloat32m8_t v_sum = __riscv_vfadd_vv_f32m8(v_head, v_tail, vl);
            __riscv_vse32_v_f32m8(curr + j, v_sum, vl);
            j += vl;
            remaining -= vl;
        }

        prev = curr;
    }

    int start = n / 2 + 1;
    size_t count = (size_t)(n - start + 1);
    float *pans = dp + (size_t)(n - 1) * (size_t)w + (size_t)start;

    size_t vlmax = __riscv_vsetvl_e32m8(count);
    vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    size_t idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m8(count - idx);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(pans + idx, vl);
        vacc = __riscv_vfadd_vv_f32m8(vacc, v, vl);
        idx += vl;
    }

    (void)__riscv_vsetvl_e32m1(1);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    size_t vlred = __riscv_vsetvl_e32m8(vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m8_f32m1(vacc, vzero, vlred);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}
