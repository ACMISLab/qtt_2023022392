/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0109
 * Dataset record id: seed_125_codenet_snippet_09d3e6861173ec69
 * sample_id: seed_125_codenet_snippet_09d3e6861173ec69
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
float seed_fn_125_codenet_snip(const _Float16 *restrict v, float *restrict dp, int n) {
    for (int j = 0; j <= n; ++j) {
        dp[j] = 0.0f;
    }
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        float pi = (float)v[i];
        for (int j = i + 1; j >= 0; --j) {
            float stay = dp[j] * (1.0f - pi);
            float take = j > 0 ? dp[j - 1] * pi : 0.0f;
            dp[j] = stay + take;
        }
    }

    float ans = 0.0f;
    for (int j = n / 2 + 1; j <= n; ++j) {
        ans += dp[j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_125_codenet_snip(const _Float16 *restrict v, float *restrict dp, int n) {
    if (n < 0) {
        dp[0] = 1.0f;
        return 0.0f;
    }

    const size_t n1 = (size_t)n + 1;
    size_t j0 = 0;
    while (j0 < n1) {
        size_t vl = __riscv_vsetvl_e32m4(n1 - j0);
        vfloat32m4_t z = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        __riscv_vse32_v_f32m4(dp + j0, z, vl);
        j0 += vl;
    }
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        const float pi = (float)v[i];
        const float qi = 1.0f - pi;

        int j_end = i + 1;
        while (j_end > 0) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)j_end);
            int base = j_end - (int)vl + 1;

            vfloat32m4_t dj = __riscv_vle32_v_f32m4(dp + base, vl);
            vfloat32m4_t djm1 = __riscv_vle32_v_f32m4(dp + base - 1, vl);

            vfloat32m4_t out = __riscv_vfadd_vv_f32m4(__riscv_vfmul_vf_f32m4(dj, qi, vl),
                                                      __riscv_vfmul_vf_f32m4(djm1, pi, vl), vl);
            __riscv_vse32_v_f32m4(dp + base, out, vl);
            j_end = base - 1;
        }
        dp[0] = dp[0] * qi;
    }

    int start = n / 2 + 1;
    if (start > n) return 0.0f;

    const float *restrict tail = dp + start;
    const size_t len = (size_t)(n - start + 1);

    size_t vlmax = __riscv_vsetvl_e32m4(len);
    vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    size_t j = 0;
    while (j < len) {
        size_t vl = __riscv_vsetvl_e32m4(len - j);
        vfloat32m4_t x = __riscv_vle32_v_f32m4(tail + j, vl);
        acc = __riscv_vfadd_vv_f32m4(acc, x, vl);
        j += vl;
    }

    (void)__riscv_vsetvl_e32m4(vlmax);
    vfloat32m1_t red = __riscv_vfredusum_vs_f32m4_f32m1(acc, __riscv_vfmv_v_f_f32m1(0.0f, vlmax), vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(red);
}
