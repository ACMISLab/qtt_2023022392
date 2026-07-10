/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0107
 * Dataset record id: seed_123_codenet_snippet_c1a213db9c9a0f96
 * sample_id: seed_123_codenet_snippet_c1a213db9c9a0f96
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
void seed_fn_123_codenet_snip(const _Float16 *restrict p, float *restrict dp, int n) {
    int cols = n + 1;
    for (int i = 0; i <= n; i++) {
        for (int j = 0; j <= n; j++) {
            dp[i * cols + j] = 0.0f;
        }
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float pi = (float)p[i - 1];
        for (int j = 0; j <= i; j++) {
            float left = dp[(i - 1) * cols + j] * (1.0f - pi);
            float right = (j == 0) ? 0.0f : dp[(i - 1) * cols + (j - 1)] * pi;
            dp[i * cols + j] = left + right;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_123_codenet_snip(const _Float16 *restrict p, float *restrict dp, int n) {
    int cols = n + 1;

    if (n < 0) {
        dp[0] = 1.0f;
        return;
    }

    const size_t n1 = (size_t)n + 1;
    const size_t total = n1 * (size_t)cols;

    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m4(total - idx);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(dp + idx, z, vl);
        idx += vl;
    }

    dp[0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        const float pi = (float)p[i - 1];
        const float qi = 1.0f - pi;

        float *restrict row = dp + (size_t)i * (size_t)cols;
        const float *restrict prev = dp + (size_t)(i - 1) * (size_t)cols;

        size_t j = 0;
        const size_t len = (size_t)i + 1;
        while (j < len) {
            size_t vl = __riscv_vsetvl_e32m4(len - j);

            vfloat32m4_t prev_v = __riscv_vle32_v_f32m4(prev + j, vl);
            vfloat32m4_t left = __riscv_vfmul_vf_f32m4(prev_v, qi, vl);

            vfloat32m4_t prev_m1;
            if (j == 0) {
                vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
                prev_m1 = __riscv_vslideup_vx_f32m4(vzero, prev_v, 1, vl);
            } else {
                prev_m1 = __riscv_vle32_v_f32m4(prev + j - 1, vl);
            }
            vfloat32m4_t right = __riscv_vfmul_vf_f32m4(prev_m1, pi, vl);

            __riscv_vse32_v_f32m4(row + j, __riscv_vfadd_vv_f32m4(left, right, vl), vl);
            j += vl;
        }
    }
}
