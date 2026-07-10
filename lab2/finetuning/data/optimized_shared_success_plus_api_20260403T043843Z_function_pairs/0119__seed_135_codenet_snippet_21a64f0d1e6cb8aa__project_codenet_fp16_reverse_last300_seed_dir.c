/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0119
 * Dataset record id: seed_135_codenet_snippet_21a64f0d1e6cb8aa
 * sample_id: seed_135_codenet_snippet_21a64f0d1e6cb8aa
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
float seed_fn_135_codenet_snip(int n, const _Float16 *restrict a, float *restrict dp) {
    int stride = n + 1;
    dp[0 * stride + 0] = 1.0f;
    for (int j = 1; j <= n; ++j) {
        dp[0 * stride + j] = 0.0f;
    }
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
    float ans = 0.0f;
    int m = n / 2 + 1;
    for (int j = m; j <= n; ++j) {
        ans += dp[n * stride + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_135_codenet_snip(int n, const _Float16 *restrict a, float *restrict dp) {
    int stride = n + 1;
    dp[0 * stride + 0] = 1.0f;
    {
        int j = 1;
        while (j <= n) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j + 1));
            vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            __riscv_vse32_v_f32m4(dp + j, vzero, vl);
            j += (int)vl;
        }
    }

    for (int i = 1; i <= n; ++i) {
        const float *prev_row = dp + (size_t)(i - 1) * (size_t)stride;
        float *cur_row = dp + (size_t)i * (size_t)stride;

        float ai = (float)a[i];
        float one_minus = 1.0f - ai;
        cur_row[0] = prev_row[0] * one_minus;

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(i - j + 1));
            vfloat32m4_t vhead = __riscv_vle32_v_f32m4(prev_row + (j - 1), vl);
            vfloat32m4_t vtail = __riscv_vle32_v_f32m4(prev_row + j, vl);
            vfloat32m4_t v0 = __riscv_vfmul_vf_f32m4(vhead, ai, vl);
            vfloat32m4_t v1 = __riscv_vfmul_vf_f32m4(vtail, one_minus, vl);
            vfloat32m4_t vres = __riscv_vfadd_vv_f32m4(v0, v1, vl);
            __riscv_vse32_v_f32m4(cur_row + j, vres, vl);
            j += (int)vl;
        }
    }

    float ans = 0.0f;
    int m = n / 2 + 1;
    if (m <= n) {
        const float *row_n = dp + (size_t)n * (size_t)stride;
        size_t vlmax = __riscv_vsetvl_e32m4((size_t)(n - m + 1));
        vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

        int j = m;
        while (j <= n) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j + 1));
            vfloat32m4_t v = __riscv_vle32_v_f32m4(row_n + j, vl);
            vacc = __riscv_vfadd_vv_f32m4(vacc, v, vl);
            j += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(1);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        size_t vlred = __riscv_vsetvl_e32m4(vlmax);
        vfloat32m1_t vres = __riscv_vfredosum_vs_f32m4_f32m1(vacc, vzero, vlred);
        ans = __riscv_vfmv_f_s_f32m1_f32(vres);
    }
    return ans;
}
