/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0123
 * Dataset record id: seed_139_codenet_snippet_6532a50a200d7686
 * sample_id: seed_139_codenet_snippet_6532a50a200d7686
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
float seed_fn_139_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    float *cur = dp;
    float *next = dp + (n + 1);
    for (int j = 0; j <= n; ++j) {
        cur[j] = 0.0f;
        next[j] = 0.0f;
    }
    cur[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        float pi = (float)p[i];
        for (int j = 0; j <= n; ++j) {
            next[j] = 0.0f;
        }
        for (int j = 0; j <= i; ++j) {
            next[j] += cur[j] * (1.0f - pi);
            next[j + 1] += cur[j] * pi;
        }
        float *tmp = cur;
        cur = next;
        next = tmp;
    }

    int target = n / 2 + (n & 1);
    return cur[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_139_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    if (n <= 0) {
        dp[0] = 1.0f;
        return (n == 0) ? 1.0f : 0.0f;
    }

    float *cur = dp;
    float *next = dp + (n + 1);

    const size_t len = (size_t)n + 1u;
    size_t idx = 0;
    while (idx < (len * 2u)) {
        size_t vl = __riscv_vsetvl_e32m8((len * 2u) - idx);
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, vz, vl);
        idx += vl;
    }
    cur[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        const float pi = (float)p[i];
        const float one_minus_pi = 1.0f - pi;

        next[0] = cur[0] * one_minus_pi;

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(i - j + 1));
            vfloat32m8_t vcur_j = __riscv_vle32_v_f32m8(cur + j, vl);
            vfloat32m8_t vcur_jm1 = __riscv_vle32_v_f32m8(cur + (j - 1), vl);
            vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vcur_j, one_minus_pi, vl);
            vout = __riscv_vfmacc_vf_f32m8(vout, pi, vcur_jm1, vl);
            __riscv_vse32_v_f32m8(next + j, vout, vl);
            j += (int)vl;
        }

        next[i + 1] = cur[i] * pi;

        float *tmp = cur;
        cur = next;
        next = tmp;
    }

    const int target = n / 2 + (n & 1);
    return cur[target];
}
