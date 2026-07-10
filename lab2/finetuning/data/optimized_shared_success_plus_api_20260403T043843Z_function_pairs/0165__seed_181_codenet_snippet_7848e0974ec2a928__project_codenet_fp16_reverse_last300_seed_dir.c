/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0165
 * Dataset record id: seed_181_codenet_snippet_7848e0974ec2a928
 * sample_id: seed_181_codenet_snippet_7848e0974ec2a928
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
float seed_fn_181_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    int stride = n + 1;
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        dp[i] = 0.0f;
    }
    for (int i = 1; i <= n; ++i) {
        float pi = (float)p[i];
        dp[i] = dp[i - 1] * (1.0f - pi);
    }
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= n; ++j) {
            float pj = (float)p[j];
            dp[i * stride + j] = dp[(i - 1) * stride + (j - 1)] * pj + dp[i * stride + (j - 1)] * (1.0f - pj);
        }
    }
    float tot = 0.0f;
    for (int i = n / 2 + 1; i <= n; ++i) {
        tot += dp[i * stride + n];
    }
    return tot;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_181_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    const int stride = n + 1;
    const long stride_bytes = (long)stride * (long)sizeof(float);

    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        dp[i] = 0.0f;
    }

    for (int j = 1; j <= n; ++j) {
        const float pj = (float)p[j];
        const float one_minus_pj = 1.0f - pj;

        dp[j] = dp[j - 1] * one_minus_pj;

        size_t i = 1;
        while (i <= (size_t)n) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)n - i + 1);
            float *base_prev0 = dp + (i - 1) * (size_t)stride + (size_t)(j - 1);
            float *base_prev1 = dp + i * (size_t)stride + (size_t)(j - 1);
            vfloat32m1_t v_prev0 = __riscv_vlse32_v_f32m1(base_prev0, stride_bytes, vl);
            vfloat32m1_t v_prev1 = __riscv_vlse32_v_f32m1(base_prev1, stride_bytes, vl);
            vfloat32m1_t v_acc = __riscv_vfmul_vf_f32m1(v_prev1, one_minus_pj, vl);
            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, pj, v_prev0, vl);
            float *base_out = dp + i * (size_t)stride + (size_t)j;
            __riscv_vsse32_v_f32m1(base_out, stride_bytes, v_acc, vl);
            i += vl;
        }
    }

    const int start = n / 2 + 1;
    size_t idx = (size_t)start;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    while (idx <= (size_t)n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n - idx + 1);
        float *base = dp + idx * (size_t)stride + (size_t)n;
        vfloat32m1_t v = __riscv_vlse32_v_f32m1(base, stride_bytes, vl);
        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v, vl);
        idx += vl;
    }
    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t v_red = __riscv_vfredusum_vs_f32m1_f32m1(v_sum, v_zero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(v_red);
}
