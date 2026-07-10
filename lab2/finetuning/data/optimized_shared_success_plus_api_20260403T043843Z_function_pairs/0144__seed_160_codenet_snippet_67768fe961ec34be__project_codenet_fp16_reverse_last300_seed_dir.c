/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0144
 * Dataset record id: seed_160_codenet_snippet_67768fe961ec34be
 * sample_id: seed_160_codenet_snippet_67768fe961ec34be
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
void seed_fn_160_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    int w = n + 1;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n; ++j) {
            dp[i * w + j] = 0.0f;
        }
    }
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= i; ++j) {
            if (i == 0) {
                if (j == 0) {
                    dp[i * w + j] = 1.0f;
                } else {
                    dp[i * w + j] = 0.0f;
                }
            } else if (j == 0) {
                float pi = (float)p[i - 1];
                dp[i * w + j] = (1.0f - pi) * dp[(i - 1) * w + j];
            } else {
                float pi = (float)p[i - 1];
                float stay = (1.0f - pi) * dp[(i - 1) * w + j];
                float add = pi * dp[(i - 1) * w + (j - 1)];
                dp[i * w + j] = stay + add;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_160_codenet_snip(int n, const _Float16 *restrict p,
                             float *restrict dp) {
    if (n < 0) {
        return;
    }

    size_t w = (size_t)n + 1;
    size_t total = w * w;

    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - idx);
        vfloat32m8_t v0 = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, v0, vl);
        idx += vl;
    }

    dp[0] = 1.0f;

    float *prev = dp;
    for (int i = 1; i <= n; ++i) {
        float *curr = prev + w;
        float pi = (float)p[i - 1];
        float qi = 1.0f - pi;

        curr[0] = qi * prev[0];

        size_t j = 1;
        size_t remaining = (size_t)i;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vfloat32m8_t v_prev_j = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t v_prev_jm1 = __riscv_vle32_v_f32m8(prev + (j - 1), vl);
            vfloat32m8_t v_stay = __riscv_vfmul_vf_f32m8(v_prev_j, qi, vl);
            vfloat32m8_t v_add = __riscv_vfmul_vf_f32m8(v_prev_jm1, pi, vl);
            vfloat32m8_t v_sum = __riscv_vfadd_vv_f32m8(v_stay, v_add, vl);
            __riscv_vse32_v_f32m8(curr + j, v_sum, vl);
            j += vl;
            remaining -= vl;
        }

        prev = curr;
    }
}
