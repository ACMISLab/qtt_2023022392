/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0158
 * Dataset record id: seed_174_codenet_snippet_6df6449f099ca463
 * sample_id: seed_174_codenet_snippet_6df6449f099ca463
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
float seed_fn_174_codenet_snip(const _Float16 *restrict a, int countOfT, int n, float *restrict dp) {
    int cols = n + 1;
    int rows = countOfT + 1;
    for (int i = 0; i < rows * cols; ++i) {
        dp[i] = 0.0f;
    }
    for (int i = 0; i <= countOfT; ++i) {
        int row = i * cols;
        for (int j = 0; j <= n; ++j) {
            if (j == 0) {
                dp[row + j] = 1.0f;
            } else if (i == 0) {
                float aj = (float)a[j - 1];
                dp[row + j] = dp[row + j - 1] * aj;
            } else {
                float aj = (float)a[j - 1];
                float left = dp[row + j - 1] * aj;
                float up_left = dp[(i - 1) * cols + j - 1] * (1.0f - aj);
                dp[row + j] = left + up_left;
            }
        }
    }
    return dp[countOfT * cols + n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_174_codenet_snip(const _Float16 *restrict a, int countOfT, int n, float *restrict dp) {
    int cols = n + 1;
    dp[0] = 1.0f;
    for (int i = 1; i <= countOfT; ++i) {
        dp[i * cols] = 1.0f;
    }
    ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(float);
    for (int j = 1; j <= n; ++j) {
        float aj = (float)a[j - 1];
        float bj = 1.0f - aj;
        dp[j] = dp[j - 1] * aj;
        for (int i = 1; i <= countOfT;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(countOfT - i + 1));
            const float *base_prev_col = dp + i * cols + (j - 1);
            const float *base_up_col = dp + (i - 1) * cols + (j - 1);
            vfloat32m1_t vprev = __riscv_vlse32_v_f32m1(base_prev_col, stride, vl);
            vfloat32m1_t vup = __riscv_vlse32_v_f32m1(base_up_col, stride, vl);
            vfloat32m1_t v = __riscv_vfmul_vf_f32m1(vprev, aj, vl);
            v = __riscv_vfmacc_vf_f32m1(v, bj, vup, vl);
            __riscv_vsse32_v_f32m1(dp + i * cols + j, stride, v, vl);
            i += (int)vl;
        }
    }
    return dp[countOfT * cols + n];
}
