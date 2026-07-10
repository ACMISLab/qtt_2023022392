/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0122
 * Dataset record id: seed_138_codenet_snippet_1822652d9a5868e0
 * sample_id: seed_138_codenet_snippet_1822652d9a5868e0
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
float seed_fn_138_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    int stride = n + 1;
    for (int j = 0; j <= n; j++) {
        for (int i = 0; i <= n; i++) {
            dp[j * stride + i] = 0.0f;
        }
    }
    dp[0 * stride + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float pi = (float)p[i];
        dp[0 * stride + i] = (1.0f - pi) * dp[0 * stride + (i - 1)];
    }
    for (int i = 1; i <= n; i++) {
        float pi = (float)p[i];
        for (int j = 1; j <= i; j++) {
            float from_less = dp[(j - 1) * stride + (i - 1)] * pi;
            float from_same = dp[j * stride + (i - 1)] * (1.0f - pi);
            dp[j * stride + i] = from_less + from_same;
        }
    }
    float res = 0.0f;
    int m = n / 2 + 1;
    for (int j = m; j <= n; j++) {
        res += dp[j * stride + n];
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_138_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    if (n < 0) {
        dp[0] = 1.0f;
        return 0.0f;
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

    float *dp_row0 = dp;
    for (int i = 1; i <= n; ++i) {
        const float pi = (float)p[i];
        dp_row0[i] = (1.0f - pi) * dp_row0[i - 1];
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)(stride * sizeof(float));
    for (int i = 1; i <= n; ++i) {
        const float pi = (float)p[i];
        const float one_minus_pi = 1.0f - pi;

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(i - j + 1));
            const float *prev_less = dp + (size_t)(j - 1) * stride + (size_t)(i - 1);
            const float *prev_same = dp + (size_t)j * stride + (size_t)(i - 1);
            float *out = dp + (size_t)j * stride + (size_t)i;

            vfloat32m8_t vless = __riscv_vlse32_v_f32m8(prev_less, stride_bytes, vl);
            vfloat32m8_t vsame = __riscv_vlse32_v_f32m8(prev_same, stride_bytes, vl);
            vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vless, pi, vl);
            vout = __riscv_vfmacc_vf_f32m8(vout, one_minus_pi, vsame, vl);
            __riscv_vsse32_v_f32m8(out, stride_bytes, vout, vl);

            j += (int)vl;
        }
    }

    float res = 0.0f;
    const int m = n / 2 + 1;
    if (m <= n) {
        const size_t len = (size_t)(n - m + 1);
        const size_t vlmax = __riscv_vsetvl_e32m8(len);
        vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        int j = m;
        while (j <= n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - j + 1));
            const float *base = dp + (size_t)j * stride + (size_t)n;
            vfloat32m8_t v = __riscv_vlse32_v_f32m8(base, stride_bytes, vl);
            vacc = __riscv_vfadd_vv_f32m8(vacc, v, vl);
            j += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        size_t vlred = __riscv_vsetvl_e32m8(vlmax);
        vfloat32m1_t vres = __riscv_vfredosum_vs_f32m8_f32m1(vacc, vzero, vlred);
        res = __riscv_vfmv_f_s_f32m1_f32(vres);
    }
    return res;
}
