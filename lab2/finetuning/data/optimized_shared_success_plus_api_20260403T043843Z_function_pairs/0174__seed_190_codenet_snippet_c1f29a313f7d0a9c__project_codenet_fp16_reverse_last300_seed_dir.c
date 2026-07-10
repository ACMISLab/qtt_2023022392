/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0174
 * Dataset record id: seed_190_codenet_snippet_c1f29a313f7d0a9c
 * sample_id: seed_190_codenet_snippet_c1f29a313f7d0a9c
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
float seed_fn_190_codenet_snip(int n, const _Float16 *restrict P, float *restrict dp) {
    for (int j = 0; j <= n; ++j) {
        dp[j] = 0.0f;
    }
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        float pi = (float)P[i];
        for (int j = i + 1; j >= 0; --j) {
            float stay = dp[j] * (1.0f - pi);
            float take = j > 0 ? dp[j - 1] * pi : 0.0f;
            dp[j] = stay + take;
        }
    }

    float ans = 0.0f;
    for (int j = 0; j <= n; ++j) {
        float margin = (float)(2 * j - n);
        if (margin > 0.0f) {
            ans += dp[j] * margin;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_190_codenet_snip(int n, const _Float16 *restrict P, float *restrict dp) {
    if (n < 0) {
        dp[0] = 1.0f;
        return 0.0f;
    }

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
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        float hi = (float)P[i];
        float lo = 1.0f - hi;

        int j = i + 1;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)j);
            int base = j - (int)vl + 1;
            vfloat32m4_t vcur = __riscv_vle32_v_f32m4(dp + base, vl);
            vfloat32m4_t vprev = __riscv_vle32_v_f32m4(dp + base - 1, vl);
            vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vcur, lo, vl);
            vout = __riscv_vfmacc_vf_f32m4(vout, hi, vprev, vl);
            __riscv_vse32_v_f32m4(dp + base, vout, vl);
            j = base - 1;
        }
        dp[0] = dp[0] * lo;
    }

    int start = n / 2 + 1;
    int count = n - start + 1;
    if (count <= 0) {
        return 0.0f;
    }

    float margin0 = (float)(2 * start - n);

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)count);
    vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

    int idx = 0;
    while (idx < count) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(count - idx));
        vfloat32m4_t vdp = __riscv_vle32_v_f32m4(dp + start + idx, vl);

        vuint32m4_t voff = __riscv_vid_v_u32m4(vl);
        voff = __riscv_vadd_vx_u32m4(voff, (unsigned)idx, vl);
        vfloat32m4_t voff_f = __riscv_vfcvt_f_xu_v_f32m4(voff, vl);

        vfloat32m4_t vmargin = __riscv_vfmul_vf_f32m4(voff_f, 2.0f, vl);
        vmargin = __riscv_vfadd_vf_f32m4(vmargin, margin0, vl);

        vfloat32m4_t vprod = __riscv_vfmul_vv_f32m4(vdp, vmargin, vl);
        vacc = __riscv_vfadd_vv_f32m4(vacc, vprod, vl);
        idx += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(1);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    size_t vlred = __riscv_vsetvl_e32m4(vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m4_f32m1(vacc, vzero, vlred);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}
