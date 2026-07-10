/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0117
 * Dataset record id: seed_133_codenet_snippet_1a3103c8ba01e3c6
 * sample_id: seed_133_codenet_snippet_1a3103c8ba01e3c6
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
void seed_fn_133_codenet_snip(int N, int max_tails, const _Float16 *restrict arr, float *restrict dp) {
    int stride = max_tails + 1;
    float a0 = (float)arr[0];
    dp[0 * stride + 0] = a0;
    if (max_tails >= 1) {
        dp[0 * stride + 1] = 1.0f - a0;
    }
    for (int tails = 2; tails <= max_tails; tails++) {
        dp[0 * stride + tails] = 0.0f;
    }
    for (int coins = 1; coins <= N; coins++) {
        float ai = (float)arr[coins];
        dp[coins * stride + 0] = ai * dp[(coins - 1) * stride + 0];
    }
    for (int tails = 1; tails <= max_tails; tails++) {
        for (int coins = 1; coins <= N; coins++) {
            float ai = (float)arr[coins];
            float same_tails = dp[(coins - 1) * stride + tails];
            float prev_tails = dp[(coins - 1) * stride + (tails - 1)];
            dp[coins * stride + tails] = ai * same_tails + (1.0f - ai) * prev_tails;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_133_codenet_snip(int N, int max_tails, const _Float16 *restrict arr, float *restrict dp) {
    int stride = max_tails + 1;
    float a0 = (float)arr[0];
    dp[0 * stride + 0] = a0;
    if (max_tails >= 1) {
        dp[0 * stride + 1] = 1.0f - a0;
    }
    if (max_tails >= 2) {
        int tails = 2;
        while (tails <= max_tails) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(max_tails - tails + 1));
            vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            __riscv_vse32_v_f32m4(dp + tails, vzero, vl);
            tails += (int)vl;
        }
    }

    for (int coins = 1; coins <= N; coins++) {
        const float *prev_row = dp + (size_t)(coins - 1) * (size_t)stride;
        float *cur_row = dp + (size_t)coins * (size_t)stride;

        float ai = (float)arr[coins];
        float one_minus = 1.0f - ai;
        cur_row[0] = ai * prev_row[0];

        int tails = 1;
        while (tails <= max_tails) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(max_tails - tails + 1));
            vfloat32m4_t vsame = __riscv_vle32_v_f32m4(prev_row + tails, vl);
            vfloat32m4_t vprev = __riscv_vle32_v_f32m4(prev_row + (tails - 1), vl);
            vfloat32m4_t v0 = __riscv_vfmul_vf_f32m4(vsame, ai, vl);
            vfloat32m4_t v1 = __riscv_vfmul_vf_f32m4(vprev, one_minus, vl);
            vfloat32m4_t vres = __riscv_vfadd_vv_f32m4(v0, v1, vl);
            __riscv_vse32_v_f32m4(cur_row + tails, vres, vl);
            tails += (int)vl;
        }
    }
}
