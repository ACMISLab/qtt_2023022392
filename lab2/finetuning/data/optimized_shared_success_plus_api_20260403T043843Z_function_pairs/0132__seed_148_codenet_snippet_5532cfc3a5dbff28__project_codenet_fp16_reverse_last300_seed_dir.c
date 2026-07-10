/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0132
 * Dataset record id: seed_148_codenet_snippet_5532cfc3a5dbff28
 * sample_id: seed_148_codenet_snippet_5532cfc3a5dbff28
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
float seed_fn_148_codenet_snip(int n, const _Float16 *restrict p) {
    if (n < 0) {
        return 0.0f;
    }
    if (n == 0) {
        return 1.0f;
    }

    float dp[n + 1];
    for (int j = 0; j <= n; ++j) {
        dp[j] = 0.0f;
    }
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        float pi = (float)p[i];
        for (int j = i + 1; j >= 0; --j) {
            float stay = dp[j] * (1.0f - pi);
            float take = j > 0 ? dp[j - 1] * pi : 0.0f;
            dp[j] = stay + take;
        }
    }
    return dp[n / 2];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_148_codenet_snip(int n, const _Float16 *restrict p) {
    if (n < 0) {
        return 0.0f;
    }
    if (n == 0) {
        return 1.0f;
    }

    const int half = n / 2;
    float dp0[half + 1];
    float dp1[half + 1];
    for (int j = 0; j <= half; ++j) {
        dp0[j] = 0.0f;
    }
    dp0[0] = 1.0f;

    float *dp_prev = dp0;
    float *dp_cur = dp1;
    for (int i = 1; i <= n; ++i) {
        const float pi = (float)p[i - 1];
        const float q = 1.0f - pi;

        dp_cur[0] = q * dp_prev[0];

        const int j_end = (i < half) ? i : half;
        int j = 1;
        while (j <= j_end) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j + 1));
            const vfloat32m1_t v_prev = __riscv_vle32_v_f32m1(&dp_prev[j], vl);
            const vfloat32m1_t v_prev_m1 = __riscv_vle32_v_f32m1(&dp_prev[j - 1], vl);
            const vfloat32m1_t v0 = __riscv_vfmul_vf_f32m1(v_prev, q, vl);
            const vfloat32m1_t v1 = __riscv_vfmul_vf_f32m1(v_prev_m1, pi, vl);
            const vfloat32m1_t v_out = __riscv_vfadd_vv_f32m1(v0, v1, vl);
            __riscv_vse32_v_f32m1(&dp_cur[j], v_out, vl);
            j += (int)vl;
        }
        if (i < half) {
            dp_cur[i + 1] = 0.0f;
        }

        float *tmp = dp_prev;
        dp_prev = dp_cur;
        dp_cur = tmp;
    }

    return dp_prev[half];
}
