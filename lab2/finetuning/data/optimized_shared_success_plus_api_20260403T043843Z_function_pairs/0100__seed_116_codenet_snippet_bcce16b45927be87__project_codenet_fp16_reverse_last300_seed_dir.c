/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0100
 * Dataset record id: seed_116_codenet_snippet_bcce16b45927be87
 * sample_id: seed_116_codenet_snippet_bcce16b45927be87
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
void seed_fn_116_codenet_snip(const _Float16 *restrict h, int n, float *restrict dp, float *restrict res_out) {
    int W = n + 1;
    int i;
    int j;
    float res = 0.0f;

    for (i = 0; i < W * W; ++i) {
        dp[i] = 0.0f;
    }
    dp[0] = 1.0f;

    for (i = 1; i < n + 1; ++i) {
        float hi = (float)h[i - 1];
        for (j = 0; j <= i; ++j) {
            if (j == 0) {
                dp[i * W + j] = (1.0f - hi) * dp[(i - 1) * W + j];
            } else {
                dp[i * W + j] = hi * dp[(i - 1) * W + (j - 1)] + (1.0f - hi) * dp[(i - 1) * W + j];
            }
        }
    }

    for (i = n; i > (n / 2); --i) {
        res += dp[n * W + i];
    }
    res_out[0] = res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_116_codenet_snip(const _Float16 *restrict h, int n, float *restrict dp, float *restrict res_out) {
    int W = n + 1;
    float res = 0.0f;

    int total = W * W;
    if (total > 0) {
        size_t idx = 0;
        size_t total_sz = (size_t)total;
        while (idx < total_sz) {
            size_t vl = __riscv_vsetvl_e32m1(total_sz - idx);
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(dp + idx, vz, vl);
            idx += vl;
        }
    }
    dp[0] = 1.0f;

    for (int i = 1; i < n + 1; ++i) {
        float hi = (float)h[i - 1];
        float him1 = 1.0f - hi;
        float *curr = dp + (size_t)i * (size_t)W;
        float *prev = dp + (size_t)(i - 1) * (size_t)W;

        curr[0] = him1 * prev[0];

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1 - j));
            vfloat32m1_t vprev_jm1 = __riscv_vle32_v_f32m1(prev + (j - 1), vl);
            vfloat32m1_t vprev_j = __riscv_vle32_v_f32m1(prev + j, vl);
            vfloat32m1_t vres = __riscv_vfmul_vf_f32m1(vprev_j, him1, vl);
            vres = __riscv_vfmacc_vf_f32m1(vres, hi, vprev_jm1, vl);
            __riscv_vse32_v_f32m1(curr + j, vres, vl);
            j += (int)vl;
        }
    }

    int start = (n / 2) + 1;
    if (n >= 0 && start <= n) {
        const float *row = dp + (size_t)n * (size_t)W;
        size_t count = (size_t)(n - start + 1);
        size_t vlmax = __riscv_vsetvl_e32m1(count);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        size_t off = 0;
        while (count - off >= vlmax) {
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row + start + off, vlmax);
            vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
            off += vlmax;
        }
        if (off < count) {
            size_t tail = count - off;
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row + start + off, tail);
            vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, v, tail);
        }

        vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, v0, vlmax);
        res = __riscv_vfmv_f_s_f32m1_f32(vred);
    }
    res_out[0] = res;
}
