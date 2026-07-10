/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0166
 * Dataset record id: seed_182_codenet_snippet_8abb071f722e1393
 * sample_id: seed_182_codenet_snippet_8abb071f722e1393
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
float seed_fn_182_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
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

    float best = 0.0f;
    for (int j = 0; j <= n; ++j) {
        if (dp[j] > best) {
            best = dp[j];
        }
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_182_codenet_snip(int n, const _Float16 *restrict p, float *restrict dp) {
    size_t idx = 0;
    while (idx <= (size_t)n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n - idx + 1);
        __riscv_vse32_v_f32m1(dp + idx, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        idx += vl;
    }
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        const float pi = (float)p[i];
        const float one_minus_pi = 1.0f - pi;

        int j = i + 1;
        while (j >= 1) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)j);
            const int start = j - (int)vl + 1;

            vfloat32m1_t v_cur = __riscv_vle32_v_f32m1(dp + (size_t)start, vl);
            const float prev0 = dp[(size_t)start - 1];
            vfloat32m1_t v_prev = __riscv_vfslide1up_vf_f32m1(v_cur, prev0, vl);

            vfloat32m1_t v_new = __riscv_vfmul_vf_f32m1(v_cur, one_minus_pi, vl);
            v_new = __riscv_vfmacc_vf_f32m1(v_new, pi, v_prev, vl);
            __riscv_vse32_v_f32m1(dp + (size_t)start, v_new, vl);

            j = start - 1;
        }
        dp[0] = dp[0] * one_minus_pi;
    }

    idx = 0;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t v_best = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    while (idx <= (size_t)n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n - idx + 1);
        vfloat32m1_t v = __riscv_vle32_v_f32m1(dp + idx, vl);
        v_best = __riscv_vfmax_vv_f32m1(v_best, v, vl);
        idx += vl;
    }
    vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t v_red = __riscv_vfredmax_vs_f32m1_f32m1(v_best, v_zero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(v_red);
}
