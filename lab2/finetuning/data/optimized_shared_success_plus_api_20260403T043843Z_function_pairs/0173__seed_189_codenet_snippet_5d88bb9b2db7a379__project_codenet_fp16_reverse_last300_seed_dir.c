/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0173
 * Dataset record id: seed_189_codenet_snippet_5d88bb9b2db7a379
 * sample_id: seed_189_codenet_snippet_5d88bb9b2db7a379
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
float seed_fn_189_codenet_snip(int n, const _Float16 *restrict P, float *restrict dp) {
    int stride = n + 1;
    for (int j = 0; j <= n; ++j) {
        dp[j] = 0.0f;
    }
    if (n <= 0) {
        return 0.0f;
    }
    float p0 = (float)P[0];
    dp[0] = 1.0f - p0;
    dp[1] = p0;
    for (int i = 1; i < n; ++i) {
        float pi = (float)P[i];
        dp[i * stride] = (1.0f - pi) * dp[(i - 1) * stride];
    }
    for (int i = 1; i < n; ++i) {
        float pi = (float)P[i];
        for (int j = 1; j <= i + 1; ++j) {
            dp[i * stride + j] = pi * dp[(i - 1) * stride + (j - 1)] + (1.0f - pi) * dp[(i - 1) * stride + j];
        }
    }
    float ans = 0.0f;
    for (int i = n / 2 + 1; i <= n; ++i) {
        ans += dp[(n - 1) * stride + i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_189_codenet_snip(int n, const _Float16 *restrict P, float *restrict dp) {
    if (n < 0) {
        return 0.0f;
    }

    int stride = n + 1;

    // dp[0..n] = 0
    {
        int j = 0;
        while (j <= n) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j + 1));
            vfloat32m4_t vz = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            __riscv_vse32_v_f32m4(dp + j, vz, vl);
            j += (int)vl;
        }
    }

    if (n <= 0) {
        return 0.0f;
    }

    float p0 = (float)P[0];
    dp[0] = 1.0f - p0;
    dp[1] = p0;

    for (int i = 1; i < n; ++i) {
        float hi = (float)P[i];
        float lo = 1.0f - hi;
        dp[(size_t)i * (size_t)stride] = lo * dp[(size_t)(i - 1) * (size_t)stride];
    }

    for (int i = 1; i < n; ++i) {
        float hi = (float)P[i];
        float lo = 1.0f - hi;
        const float *prev = dp + (size_t)(i - 1) * (size_t)stride;
        float *curr = dp + (size_t)i * (size_t)stride;

        int j = 1;
        int j_end = i + 1;
        while (j <= j_end) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(j_end - j + 1));
            vfloat32m4_t vprev = __riscv_vle32_v_f32m4(prev + j, vl);
            vfloat32m4_t vprevm1 = __riscv_vle32_v_f32m4(prev + j - 1, vl);
            vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vprevm1, hi, vl);
            vout = __riscv_vfmacc_vf_f32m4(vout, lo, vprev, vl);
            __riscv_vse32_v_f32m4(curr + j, vout, vl);
            j += (int)vl;
        }
    }

    int start = n / 2 + 1;
    int count = n - start + 1;
    const float *row = dp + (size_t)(n - 1) * (size_t)stride + (size_t)start;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
    vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(count - idx));
        vfloat32m4_t v = __riscv_vle32_v_f32m4(row + idx, vl);
        vacc = __riscv_vfadd_vv_f32m4(vacc, v, vl);
        idx += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(1);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    size_t vlred = __riscv_vsetvl_e32m4(vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m4_f32m1(vacc, vzero, vlred);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}
