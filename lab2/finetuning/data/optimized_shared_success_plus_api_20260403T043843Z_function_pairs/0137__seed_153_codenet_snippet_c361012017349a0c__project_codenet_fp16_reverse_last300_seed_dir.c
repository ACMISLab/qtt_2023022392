/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0137
 * Dataset record id: seed_153_codenet_snippet_c361012017349a0c
 * sample_id: seed_153_codenet_snippet_c361012017349a0c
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
void seed_fn_153_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    int w = n + 1;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        float qi = 1.0f - pi;
        for (int j = 1; j <= n; ++j) {
            float left_up = dp[(i - 1) * w + (j - 1)];
            float up = dp[(i - 1) * w + j];
            dp[i * w + j] = pi * left_up + qi * up;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_153_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    const size_t w = (size_t)n + 1;

    for (size_t i = 1; i < w; ++i) {
        const float pi = (float)arr[i - 1];
        const float qi = 1.0f - pi;

        float *restrict cur = dp + i * w;
        const float *restrict prev = dp + (i - 1) * w;

        size_t j = 1;
        while (j < w) {
            size_t vl = __riscv_vsetvl_e32m8(w - j);
            vfloat32m8_t vup = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t vleft = __riscv_vle32_v_f32m8(prev + j - 1, vl);
            vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vup, qi, vl);
            vout = __riscv_vfmacc_vf_f32m8(vout, pi, vleft, vl);
            __riscv_vse32_v_f32m8(cur + j, vout, vl);
            j += vl;
        }
    }
}
