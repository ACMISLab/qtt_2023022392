/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0114
 * Dataset record id: seed_130_codenet_snippet_5a99eee5a0e1c671
 * sample_id: seed_130_codenet_snippet_5a99eee5a0e1c671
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
void seed_fn_130_codenet_snip(const _Float16 *restrict arr, float *restrict dp, int n, int max_tails) {
    int cols = max_tails + 1;
    for (int coins = 0; coins <= n; coins++) {
        for (int tails = 0; tails <= max_tails; tails++) {
            dp[coins * cols + tails] = 0.0f;
        }
    }
    dp[0] = 1.0f;
    for (int coins = 1; coins <= n; coins++) {
        float p = (float)arr[coins];
        dp[coins * cols + 0] = p * dp[(coins - 1) * cols + 0];
    }
    for (int tails = 1; tails <= max_tails; tails++) {
        for (int coins = 1; coins <= n; coins++) {
            float p = (float)arr[coins];
            dp[coins * cols + tails] = p * dp[(coins - 1) * cols + tails] + (1.0f - p) * dp[(coins - 1) * cols + (tails - 1)];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_130_codenet_snip(const _Float16 *restrict arr, float *restrict dp, int n, int max_tails) {
    int cols = max_tails + 1;

    for (int coins = 0; coins <= n; ++coins) {
        float *row = dp + (size_t)coins * (size_t)cols;
        int remaining = cols;
        int t = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            __riscv_vse32_v_f32m8(row + t, vzero, vl);
            t += (int)vl;
            remaining -= (int)vl;
        }
    }

    dp[0] = 1.0f;

    for (int coins = 1; coins <= n; ++coins) {
        float p = (float)arr[coins];
        float one_minus_p = 1.0f - p;

        const float *prev = dp + (size_t)(coins - 1) * (size_t)cols;
        float *cur = dp + (size_t)coins * (size_t)cols;

        cur[0] = p * prev[0];

        int tails = 1;
        while (tails <= max_tails) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(max_tails + 1 - tails));
            vfloat32m8_t vprev = __riscv_vle32_v_f32m8(prev + tails, vl);
            vfloat32m8_t vprevm1 = __riscv_vle32_v_f32m8(prev + (tails - 1), vl);

            vfloat32m8_t vres = __riscv_vfmul_vf_f32m8(vprev, p, vl);
            vfloat32m8_t vtmp = __riscv_vfmul_vf_f32m8(vprevm1, one_minus_p, vl);
            vres = __riscv_vfadd_vv_f32m8(vres, vtmp, vl);
            __riscv_vse32_v_f32m8(cur + tails, vres, vl);

            tails += (int)vl;
        }
    }
}
