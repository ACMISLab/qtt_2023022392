/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0180
 * Dataset record id: seed_196_codenet_snippet_a6666158700cdf12
 * sample_id: seed_196_codenet_snippet_a6666158700cdf12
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
float seed_fn_196_codenet_snip(const _Float16 *restrict v, float *restrict dp, int n) {
    int stride = n + 2;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n + 1; ++j) {
            dp[i * stride + j] = 0.0f;
        }
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)v[i - 1];
        float qi = 1.0f - pi;
        for (int j = 0; j <= i + 1; ++j) {
            dp[i * stride + j] = 0.0f;
        }
        for (int j = 0; j <= i; ++j) {
            dp[i * stride + (j + 1)] += dp[(i - 1) * stride + j] * pi;
        }
        for (int j = 0; j <= i; ++j) {
            dp[i * stride + j] += dp[(i - 1) * stride + j] * qi;
        }
    }
    float total = 0.0f;
    for (int j = 0; j <= n; ++j) {
        total += dp[n * stride + j];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_196_codenet_snip(const _Float16 *restrict v, float *restrict dp, int n) {
    int stride = n + 2;
    if (n < 0) {
        dp[0] = 1.0f;
        return 0.0f;
    }

    size_t total_elems = (size_t)(n + 1) * (size_t)stride;
    for (size_t idx = 0; idx < total_elems;) {
        size_t vl = __riscv_vsetvl_e32m8(total_elems - idx);
        vfloat32m8_t z = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, z, vl);
        idx += vl;
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)v[i - 1];
        float qi = 1.0f - pi;
        float *prev = dp + (size_t)(i - 1) * (size_t)stride;
        float *curr = prev + stride;

        curr[0] = prev[0] * qi;

        for (int j = 1; j <= i;) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(i - j + 1));
            vfloat32m8_t v_prev_j = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t v_prev_jm1 = __riscv_vle32_v_f32m8(prev + (j - 1), vl);
            vfloat32m8_t a = __riscv_vfmul_vf_f32m8(v_prev_j, qi, vl);
            vfloat32m8_t b = __riscv_vfmul_vf_f32m8(v_prev_jm1, pi, vl);
            vfloat32m8_t sum = __riscv_vfadd_vv_f32m8(a, b, vl);
            __riscv_vse32_v_f32m8(curr + j, sum, vl);
            j += (int)vl;
        }

        curr[i + 1] = prev[i] * pi;
    }
    const float *row = dp + (size_t)n * (size_t)stride;
    size_t remaining = (size_t)n + 1;
    size_t vlmax = __riscv_vsetvl_e32m8(remaining);
    vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vfloat32m8_t vdata = __riscv_vle32_v_f32m8(row, vl);
        vacc = __riscv_vfadd_vv_f32m8(vacc, vdata, vl);
        row += vl;
        remaining -= vl;
    }
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m8_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vsum);
}
