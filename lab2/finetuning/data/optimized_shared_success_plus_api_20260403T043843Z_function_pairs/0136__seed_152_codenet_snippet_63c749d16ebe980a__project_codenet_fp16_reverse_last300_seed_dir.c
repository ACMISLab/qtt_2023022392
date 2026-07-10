/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0136
 * Dataset record id: seed_152_codenet_snippet_63c749d16ebe980a
 * sample_id: seed_152_codenet_snippet_63c749d16ebe980a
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
void seed_fn_152_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    int w = n + 1;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n; ++j) {
            dp[i * w + j] = 0.0f;
        }
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        float qi = 1.0f - pi;
        for (int j = 0; j <= n; ++j) {
            if (j == 0) {
                dp[i * w + j] = dp[(i - 1) * w + j] * qi;
            } else {
                float from_head = dp[(i - 1) * w + (j - 1)] * pi;
                float from_tail = dp[(i - 1) * w + j] * qi;
                dp[i * w + j] = from_head + from_tail;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_152_codenet_snip(int n, const _Float16 *restrict arr, float *restrict dp) {
    const size_t w = (size_t)n + 1;

    size_t k = 0;
    const size_t total = w * w;
    while (k < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - k);
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + k, vz, vl);
        k += vl;
    }

    dp[0] = 1.0f;
    for (size_t i = 1; i < w; ++i) {
        const float pi = (float)arr[i - 1];
        const float qi = 1.0f - pi;

        float *restrict cur = dp + i * w;
        const float *restrict prev = dp + (i - 1) * w;

        cur[0] = prev[0] * qi;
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
