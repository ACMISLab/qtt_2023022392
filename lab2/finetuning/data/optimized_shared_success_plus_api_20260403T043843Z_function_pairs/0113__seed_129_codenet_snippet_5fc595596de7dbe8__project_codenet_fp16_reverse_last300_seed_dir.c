/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0113
 * Dataset record id: seed_129_codenet_snippet_5fc595596de7dbe8
 * sample_id: seed_129_codenet_snippet_5fc595596de7dbe8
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
float seed_fn_129_codenet_snip(const _Float16 *restrict arr, float *restrict dp, int n) {
    int cols = n + 1;
    for (int i = 0; i <= n; ++i) {
        for (int j = 0; j <= n; ++j) {
            dp[i * cols + j] = 0.0f;
        }
    }
    dp[0] = 1.0f;
    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        for (int j = 0; j <= i; ++j) {
            if (j == 0) {
                dp[i * cols + j] = dp[(i - 1) * cols + j] * (1.0f - pi);
            } else {
                dp[i * cols + j] = dp[(i - 1) * cols + j] * (1.0f - pi) + dp[(i - 1) * cols + (j - 1)] * pi;
            }
        }
    }
    float ans = 0.0f;
    for (int i = n; i > (n / 2); --i) {
        ans += dp[n * cols + i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_129_codenet_snip(const _Float16 *restrict arr, float *restrict dp, int n) {
    int cols = n + 1;

    for (int i = 0; i <= n; ++i) {
        float *row = dp + (size_t)i * (size_t)cols;
        int remaining = cols;
        int j = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            __riscv_vse32_v_f32m8(row + j, vzero, vl);
            j += (int)vl;
            remaining -= (int)vl;
        }
    }

    dp[0] = 1.0f;

    for (int i = 1; i <= n; ++i) {
        float pi = (float)arr[i - 1];
        float one_minus_pi = 1.0f - pi;

        const float *prev = dp + (size_t)(i - 1) * (size_t)cols;
        float *cur = dp + (size_t)i * (size_t)cols;

        cur[0] = prev[0] * one_minus_pi;

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(i + 1 - j));
            vfloat32m8_t vprev = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t vprevm1 = __riscv_vle32_v_f32m8(prev + (j - 1), vl);

            vfloat32m8_t vres = __riscv_vfmul_vf_f32m8(vprev, one_minus_pi, vl);
            vfloat32m8_t vtmp = __riscv_vfmul_vf_f32m8(vprevm1, pi, vl);
            vres = __riscv_vfadd_vv_f32m8(vres, vtmp, vl);
            __riscv_vse32_v_f32m8(cur + j, vres, vl);

            j += (int)vl;
        }
    }

    int start = (n / 2) + 1;
    const float *last = dp + (size_t)n * (size_t)cols + (size_t)start;
    int len = n - start + 1;

    size_t vlmax = __riscv_vsetvlmax_e32m8();
    vfloat32m8_t vsum = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    int idx = 0;
    while (idx < len) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - idx));
        vfloat32m8_t v = __riscv_vle32_v_f32m8(last + idx, vl);
        vsum = __riscv_vfadd_vv_f32m8(vsum, v, vl);
        idx += (int)vl;
    }

    vfloat32m1_t vinit = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m8_f32m1(vsum, vinit, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}
