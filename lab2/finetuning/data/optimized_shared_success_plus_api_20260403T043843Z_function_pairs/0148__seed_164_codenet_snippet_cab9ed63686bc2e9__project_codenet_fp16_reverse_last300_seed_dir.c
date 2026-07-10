/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0148
 * Dataset record id: seed_164_codenet_snippet_cab9ed63686bc2e9
 * sample_id: seed_164_codenet_snippet_cab9ed63686bc2e9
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
void seed_fn_164_codenet_snip(int n, const _Float16 *restrict heads, const _Float16 *restrict tails, float *restrict dp, int ld) {
    dp[0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float t = (float)tails[i];
        float h = (float)heads[i];
        dp[0 * ld + i] = dp[0 * ld + (i - 1)] * t;
        dp[i * ld + i] = dp[(i - 1) * ld + (i - 1)] * h;
        for (int j = 1; j < i; ++j) {
            dp[j * ld + i] = dp[j * ld + (i - 1)] * t + dp[(j - 1) * ld + (i - 1)] * h;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_164_codenet_snip(int n, const _Float16 *restrict heads, const _Float16 *restrict tails, float *restrict dp, int ld) {
    dp[0] = 1.0f;

    if (ld <= n) {
        for (int i = 1; i <= n; i++) {
            float t = (float)tails[i];
            float h = (float)heads[i];
            dp[0 * ld + i] = dp[0 * ld + (i - 1)] * t;
            dp[i * ld + i] = dp[(i - 1) * ld + (i - 1)] * h;
            for (int j = 1; j < i; ++j) {
                dp[j * ld + i] = dp[j * ld + (i - 1)] * t + dp[(j - 1) * ld + (i - 1)] * h;
            }
        }
        return;
    }

    ptrdiff_t stride = (ptrdiff_t)ld * (ptrdiff_t)sizeof(float);
    for (int i = 1; i <= n; i++) {
        float t = (float)tails[i];
        float h = (float)heads[i];

        dp[0 * ld + i] = dp[0 * ld + (i - 1)] * t;
        dp[(size_t)i * (size_t)ld + (size_t)i] =
            dp[(size_t)(i - 1) * (size_t)ld + (size_t)(i - 1)] * h;

        int j = 1;
        while (j < i) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(i - j));

            const float *base_a = dp + (size_t)(j - 1) * (size_t)ld + (size_t)(i - 1);
            const float *base_b = dp + (size_t)j * (size_t)ld + (size_t)(i - 1);
            float *base_out = dp + (size_t)j * (size_t)ld + (size_t)i;

            vfloat32m8_t va = __riscv_vlse32_v_f32m8(base_a, stride, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(base_b, stride, vl);

            vfloat32m8_t vh = __riscv_vfmul_vf_f32m8(va, h, vl);
            vfloat32m8_t vt = __riscv_vfmul_vf_f32m8(vb, t, vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vt, vh, vl);

            __riscv_vsse32_v_f32m8(base_out, stride, vres, vl);
            j += (int)vl;
        }
    }
}
