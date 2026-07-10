/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0168
 * Dataset record id: seed_184_codenet_snippet_59663f5b7b485847
 * sample_id: seed_184_codenet_snippet_59663f5b7b485847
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
float seed_fn_184_codenet_snip(int n, const _Float16 *restrict h, float *restrict dp) {
    int stride = n + 1;
    for (int j = 0; j <= n; ++j) {
        dp[j] = 0.0f;
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float hi = (float)h[i];
        for (int j = 0; j <= n; ++j) {
            if (j == 0) {
                dp[i * stride + j] = (1.0f - hi) * dp[(i - 1) * stride + j];
            } else {
                dp[i * stride + j] = hi * dp[(i - 1) * stride + (j - 1)] + (1.0f - hi) * dp[(i - 1) * stride + j];
            }
        }
    }
    int reqd_h = n / 2 + 1;
    float res = 0.0f;
    for (int i = reqd_h; i <= n; ++i) {
        res += dp[n * stride + i];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_184_codenet_snip(int n, const _Float16 *restrict h, float *restrict dp) {
    const int stride = n + 1;

    size_t j0 = 0;
    while (j0 <= (size_t)n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n - j0 + 1);
        __riscv_vse32_v_f32m1(dp + j0, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        j0 += vl;
    }
    dp[0] = 1.0f;

    for (int i = 1; i <= n; ++i) {
        const float hi = (float)h[i];
        const float one_minus_hi = 1.0f - hi;

        const float *prev = dp + (size_t)(i - 1) * (size_t)stride;
        float *out = dp + (size_t)i * (size_t)stride;

        out[0] = one_minus_hi * prev[0];

        size_t j = 1;
        while (j <= (size_t)n) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)n - j + 1);
            vfloat32m1_t v_prev = __riscv_vle32_v_f32m1(prev + j, vl);
            vfloat32m1_t v_prev_m1 = __riscv_vle32_v_f32m1(prev + (j - 1), vl);
            vfloat32m1_t v_acc = __riscv_vfmul_vf_f32m1(v_prev, one_minus_hi, vl);
            v_acc = __riscv_vfmacc_vf_f32m1(v_acc, hi, v_prev_m1, vl);
            __riscv_vse32_v_f32m1(out + j, v_acc, vl);
            j += vl;
        }
    }

    const int reqd_h = n / 2 + 1;
    float *row_n = dp + (size_t)n * (size_t)stride;
    size_t idx = (size_t)reqd_h;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t v_sum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    while (idx <= (size_t)n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n - idx + 1);
        vfloat32m1_t v = __riscv_vle32_v_f32m1(row_n + idx, vl);
        v_sum = __riscv_vfadd_vv_f32m1(v_sum, v, vl);
        idx += vl;
    }
    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t v_red = __riscv_vfredusum_vs_f32m1_f32m1(v_sum, v_zero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(v_red);
}
