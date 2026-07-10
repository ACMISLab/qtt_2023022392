/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0120
 * Dataset record id: seed_136_codenet_snippet_4bc9a028922dec06
 * sample_id: seed_136_codenet_snippet_4bc9a028922dec06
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
void seed_fn_136_codenet_snip(int n, const _Float16 *restrict a, float *restrict dp) {
    int stride = n + 1;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n; ++j) {
            dp[i * stride + j] = 0.0f;
        }
    }
    dp[0 * stride + 0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float ai = (float)a[i];
        dp[i * stride + 0] = dp[(i - 1) * stride + 0] * (1.0f - ai);
    }
    for (int i = 1; i <= n; ++i) {
        float ai = (float)a[i];
        for (int j = 1; j <= i; ++j) {
            float from_head = dp[(i - 1) * stride + (j - 1)] * ai;
            float from_tail = dp[(i - 1) * stride + j] * (1.0f - ai);
            dp[i * stride + j] = from_head + from_tail;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_136_codenet_snip(int n, const _Float16 *restrict a, float *restrict dp) {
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
        const float ai = (float)a[i];
        const float one_minus_ai = 1.0f - ai;
        const float *prev = dp + (size_t)(i - 1) * stride;
        float *curr = dp + (size_t)i * stride;

        curr[0] = prev[0] * one_minus_ai;

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(i - j + 1));
            vfloat32m8_t vprev_head = __riscv_vle32_v_f32m8(prev + (j - 1), vl);
            vfloat32m8_t vprev_tail = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vprev_head, ai, vl);
            vout = __riscv_vfmacc_vf_f32m8(vout, one_minus_ai, vprev_tail, vl);
            __riscv_vse32_v_f32m8(curr + j, vout, vl);
            j += (int)vl;
        }
    }
}
