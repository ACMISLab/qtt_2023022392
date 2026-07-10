/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0149
 * Dataset record id: seed_165_codenet_snippet_b4d1a9ce7e41db54
 * sample_id: seed_165_codenet_snippet_b4d1a9ce7e41db54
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
void seed_fn_165_codenet_snip(int n, const _Float16 *restrict heads, const _Float16 *restrict tails, float *restrict dp, int ld) {
    for (int i = 0; i <= n; i++) {
        for (int j = 0; j <= n && j < ld; j++) {
            dp[i * ld + j] = 0.0f;
        }
    }
    dp[0 * ld + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float t = (float)tails[i];
        dp[0 * ld + i] = dp[0 * ld + (i - 1)] * t;
    }
    for (int i = 1; i <= n; i++) {
        float h = (float)heads[i];
        dp[i * ld + i] = dp[(i - 1) * ld + (i - 1)] * h;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_165_codenet_snip(int n, const _Float16 *restrict heads, const _Float16 *restrict tails, float *restrict dp, int ld) {
    int init_len = n + 1;
    if (init_len > ld) {
        init_len = ld;
    }
    for (int i = 0; i <= n; i++) {
        float *row = dp + (size_t)i * (size_t)ld;
        int j = 0;
        while (j < init_len) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(init_len - j));
            vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            __riscv_vse32_v_f32m8(row + j, vz, vl);
            j += (int)vl;
        }
    }

    dp[0 * ld + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float t = (float)tails[i];
        dp[0 * ld + i] = dp[0 * ld + (i - 1)] * t;
    }
    for (int i = 1; i <= n; i++) {
        float h = (float)heads[i];
        dp[i * ld + i] = dp[(i - 1) * ld + (i - 1)] * h;
    }
}
