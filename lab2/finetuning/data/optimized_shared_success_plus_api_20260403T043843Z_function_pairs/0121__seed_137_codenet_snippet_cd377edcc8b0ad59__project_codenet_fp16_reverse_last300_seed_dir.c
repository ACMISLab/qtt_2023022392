/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0121
 * Dataset record id: seed_137_codenet_snippet_cd377edcc8b0ad59
 * sample_id: seed_137_codenet_snippet_cd377edcc8b0ad59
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
void seed_fn_137_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    int stride = n + 1;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n; ++j) {
            dp[i * stride + j] = 0.0f;
        }
    }
    dp[0 * stride + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float pi = (float)p[i - 1];
        for (int j = 0; j <= n; j++) {
            if (j == 0) {
                dp[i * stride + j] = dp[(i - 1) * stride + j] * (1.0f - pi);
            } else {
                float keep_j = dp[(i - 1) * stride + j] * (1.0f - pi);
                float take_j = dp[(i - 1) * stride + (j - 1)] * pi;
                dp[i * stride + j] = keep_j + take_j;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_137_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    if (n < 0) {
        dp[0] = 1.0f;
        return;
    }

    const size_t stride = (size_t)n + 1u;
    const size_t total = stride * stride;

    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - idx);
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, vz, vl);
        idx += vl;
    }

    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        const float pi = (float)p[i - 1];
        const float one_minus_pi = 1.0f - pi;
        const float *prev = dp + (size_t)(i - 1) * stride;
        float *curr = dp + (size_t)i * stride;

        curr[0] = prev[0] * one_minus_pi;

        int j = 1;
        while (j <= n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - j + 1));
            vfloat32m8_t vprev_j = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t vprev_jm1 = __riscv_vle32_v_f32m8(prev + (j - 1), vl);
            vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vprev_j, one_minus_pi, vl);
            vout = __riscv_vfmacc_vf_f32m8(vout, pi, vprev_jm1, vl);
            __riscv_vse32_v_f32m8(curr + j, vout, vl);
            j += (int)vl;
        }
    }
}
