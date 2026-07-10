/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0157
 * Dataset record id: seed_173_codenet_snippet_9e0af8f719e0cc26
 * sample_id: seed_173_codenet_snippet_9e0af8f719e0cc26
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
float seed_fn_173_codenet_snip(const _Float16 *restrict p, int n, float *restrict dp) {
    int cols = n + 1;
    int total = cols * cols;
    for (int k = 0; k < total; ++k) {
        dp[k] = 0.0f;
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        int row = i * cols;
        int prev = (i - 1) * cols;
        float pi = (float)p[i - 1];
        float qi = 1.0f - pi;
        for (int j = 0; j <= i; ++j) {
            if (j == 0) {
                dp[row] = dp[prev] * qi;
            } else {
                dp[row + j] = dp[prev + j] * qi + dp[prev + j - 1] * pi;
            }
        }
    }
    float ans = 0.0f;
    int start = (n + 1) / 2;
    for (int j = start; j <= n; ++j) {
        ans += dp[n * cols + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_173_codenet_snip(const _Float16 *restrict p, int n, float *restrict dp) {
    int cols = n + 1;
    int total = cols * cols;
    for (int k = 0; k < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - k));
        __riscv_vse32_v_f32m1(dp + k, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        k += (int)vl;
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        int row = i * cols;
        int prev = row - cols;
        float pi = (float)p[i - 1];
        float qi = 1.0f - pi;
        dp[row] = dp[prev] * qi;
        for (int j = 1; j <= i;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i - j + 1));
            vfloat32m1_t vprev = __riscv_vle32_v_f32m1(dp + prev + j, vl);
            vfloat32m1_t vprevm1 = __riscv_vle32_v_f32m1(dp + prev + j - 1, vl);
            vfloat32m1_t v = __riscv_vfmul_vf_f32m1(vprev, qi, vl);
            v = __riscv_vfmacc_vf_f32m1(v, pi, vprevm1, vl);
            __riscv_vse32_v_f32m1(dp + row + j, v, vl);
            j += (int)vl;
        }
    }
    int start = (n + 1) / 2;
    if (start > n) {
        return 0.0f;
    }
    const float *base = dp + n * cols + start;
    int len = n - start + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    int full_len = (len / (int)vlmax) * (int)vlmax;
    for (int off = 0; off < full_len; off += (int)vlmax) {
        vfloat32m1_t v = __riscv_vle32_v_f32m1(base + off, vlmax);
        vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
    }
    float tail_sum = 0.0f;
    for (int off = full_len; off < len; ++off) {
        tail_sum += base[off];
    }
    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, v0, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vred) + tail_sum;
}
