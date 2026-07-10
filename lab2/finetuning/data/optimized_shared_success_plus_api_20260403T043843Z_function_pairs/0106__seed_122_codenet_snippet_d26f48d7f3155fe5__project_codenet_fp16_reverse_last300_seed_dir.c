/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0106
 * Dataset record id: seed_122_codenet_snippet_d26f48d7f3155fe5
 * sample_id: seed_122_codenet_snippet_d26f48d7f3155fe5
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
void seed_fn_122_codenet_snip(const _Float16 *restrict a, float *restrict dp, int n) {
    int cols = n + 1;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= n; j++) {
            dp[i * cols + j] = 0.0f;
        }
    }
    if (n > 0) {
        float p0 = (float)a[0];
        dp[0] = 1.0f - p0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_122_codenet_snip(const _Float16 *restrict a, float *restrict dp, int n) {
    if (n <= 0) return;

    const size_t cols = (size_t)n + 1;
    const size_t total = (size_t)n * cols;

    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m4(total - idx);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(dp + idx, z, vl);
        idx += vl;
    }

    float p0 = (float)a[0];
    dp[0] = 1.0f - p0;
}
