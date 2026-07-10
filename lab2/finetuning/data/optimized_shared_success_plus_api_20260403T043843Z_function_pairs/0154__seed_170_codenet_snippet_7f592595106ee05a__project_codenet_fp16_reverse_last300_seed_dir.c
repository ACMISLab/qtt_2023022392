/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0154
 * Dataset record id: seed_170_codenet_snippet_7f592595106ee05a
 * sample_id: seed_170_codenet_snippet_7f592595106ee05a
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
float seed_fn_170_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp, int ld) {
    if (n <= 0 || ld <= 0) {
        return 0.0f;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < ld; j++) {
            dp[i * ld + j] = 0.0f;
        }
    }
    float p0 = (float)p[0];
    dp[0 * ld + 0] = 1.0f - p0;
    if (ld > 1) {
        dp[0 * ld + 1] = p0;
    }
    for (int i = 1; i < n; i++) {
        float pi = (float)p[i];
        float ti = 1.0f - pi;
        for (int j = 0; j < ld; j++) {
            dp[i * ld + j] += ti * dp[(i - 1) * ld + j];
            if (j - 1 >= 0) {
                dp[i * ld + j] += pi * dp[(i - 1) * ld + (j - 1)];
            }
        }
    }
    float ans = 0.0f;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_170_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp, int ld) {
    if (n <= 0 || ld <= 0) {
        return 0.0f;
    }

    size_t total = (size_t)n * (size_t)ld;
    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - idx);
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, vz, vl);
        idx += vl;
    }

    float p0 = (float)p[0];
    dp[0] = 1.0f - p0;
    if (ld > 1) {
        dp[1] = p0;
    }

    for (int i = 1; i < n; i++) {
        float pi = (float)p[i];
        float ti = 1.0f - pi;
        float *prev = dp + (size_t)(i - 1) * (size_t)ld;
        float *cur = dp + (size_t)i * (size_t)ld;

        cur[0] = prev[0] * ti;

        int j = 1;
        while (j < ld) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)ld - (size_t)j);
            vfloat32m8_t v_prev = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t v_prevm1 = __riscv_vle32_v_f32m8(prev + (j - 1), vl);
            vfloat32m8_t v = __riscv_vfmul_vf_f32m8(v_prev, ti, vl);
            v = __riscv_vfmacc_vf_f32m8(v, pi, v_prevm1, vl);
            __riscv_vse32_v_f32m8(cur + j, v, vl);
            j += (int)vl;
        }
    }

    return 0.0f;
}
