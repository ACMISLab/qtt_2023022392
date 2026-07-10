/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0056
 * Dataset record id: seed_065_codenet_snippet_30f7276e5f63d4a2
 * sample_id: seed_065_codenet_snippet_30f7276e5f63d4a2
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
float seed_fn_065_codenet_snip(float *restrict dp, const _Float16 *restrict in, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dp[i * cols + j] = -1.0e30f;
        }
    }
    dp[0] = 0.0f;
    int t_cur = 0;
    for (int i = 0; i < rows; ++i) {
        float x = (float)in[i];
        if (x > 0.0f) {
            t_cur += (int)x;
        }
    }
    return dp[0] + (float)t_cur;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_065_codenet_snip(float *restrict dp, const _Float16 *restrict in, int rows, int cols) {
    if (rows > 0 && cols > 0) {
        size_t total = (size_t)rows * (size_t)cols;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m8(total - idx);
            vfloat32m8_t vfill = __riscv_vfmv_v_f_f32m8(-1.0e30f, vl);
            __riscv_vse32_v_f32m8(dp + idx, vfill, vl);
            idx += vl;
        }
    }

    dp[0] = 0.0f;

    int t_cur = 0;
    for (int i = 0; i < rows; ++i) {
        float x = (float)in[i];
        if (x > 0.0f) {
            t_cur += (int)x;
        }
    }
    return dp[0] + (float)t_cur;
}
