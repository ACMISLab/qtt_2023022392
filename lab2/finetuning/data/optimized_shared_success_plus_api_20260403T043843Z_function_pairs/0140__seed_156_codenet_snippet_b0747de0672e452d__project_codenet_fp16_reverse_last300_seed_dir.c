/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0140
 * Dataset record id: seed_156_codenet_snippet_b0747de0672e452d
 * sample_id: seed_156_codenet_snippet_b0747de0672e452d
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
void seed_fn_156_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    int w = n + 1;
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        dp[i] = 0.0f;
    }
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        float qi = 1.0f - pi;
        dp[i * w] = qi * dp[(i - 1) * w];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_156_codenet_snip(int n, const _Float16 *restrict arr,
                             float *restrict dp) {
    int w = n + 1;

    dp[0] = 1.0f;

    size_t remaining = (n > 0) ? (size_t)n : 0;
    float *dst = dp + 1;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vfloat32m8_t v0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dst, v0, vl);
        dst += vl;
        remaining -= vl;
    }

    float prev = dp[0];
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        prev *= (1.0f - pi);
        dp[i * w] = prev;
    }
}
