/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0179
 * Dataset record id: seed_195_codenet_snippet_19e47491a52ff3ce
 * sample_id: seed_195_codenet_snippet_19e47491a52ff3ce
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
float seed_fn_195_codenet_snip(const _Float16 *restrict v, float *restrict dp, int n) {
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
    float ans = 0.0f;
    for (int j = (n + 1) / 2; j <= n; ++j) {
        ans += dp[n * stride + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_195_codenet_snip(const _Float16 *restrict v, float *restrict dp,
                               int n) {
    const int stride = n + 2;

    // Zero dp (size: (n+1) x (n+2)).
    const size_t total = (size_t)(n + 1) * (size_t)stride;
    size_t k = 0;
    while (k < total) {
        const size_t vl = __riscv_vsetvl_e32m8(total - k);
        __riscv_vse32_v_f32m8(dp + k, __riscv_vfmv_v_f_f32m8(0.0f, vl), vl);
        k += vl;
    }

    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        const float pi = (float)v[i - 1];
        const float qi = 1.0f - pi;

        float *restrict curr = dp + (size_t)i * (size_t)stride;
        const float *restrict prev = dp + (size_t)(i - 1) * (size_t)stride;

        curr[0] = prev[0] * qi;

        int j = 1;
        while (j <= i) {
            const size_t vl = __riscv_vsetvl_e32m8((size_t)(i - j + 1));
            const vfloat32m8_t vprev = __riscv_vle32_v_f32m8(prev + j, vl);
            const vfloat32m8_t vprevm1 =
                __riscv_vle32_v_f32m8(prev + j - 1, vl);

            const vfloat32m8_t vkeep = __riscv_vfmul_vf_f32m8(vprev, qi, vl);
            const vfloat32m8_t vadd = __riscv_vfmul_vf_f32m8(vprevm1, pi, vl);
            const vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vkeep, vadd, vl);
            __riscv_vse32_v_f32m8(curr + j, vres, vl);
            j += (int)vl;
        }

        curr[i + 1] = prev[i] * pi;
    }

    // Sum dp[n][(n+1)/2..n] with vector accumulation and a single reduction.
    const int start = (n + 1) / 2;
    const float *restrict row =
        dp + (size_t)n * (size_t)stride + (size_t)start;
    const size_t count = (size_t)(n - start + 1);
    const size_t vlmax = __riscv_vsetvl_e32m8(count);
    vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    size_t off = 0;
    while (off < count) {
        const size_t vl = __riscv_vsetvl_e32m8(count - off);
        const vfloat32m8_t vv = __riscv_vle32_v_f32m8(row + off, vl);
        vacc = __riscv_vfadd_vv_f32m8(vacc, vv, vl);
        off += vl;
    }

    const vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vacc, v0, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vsum);
}
