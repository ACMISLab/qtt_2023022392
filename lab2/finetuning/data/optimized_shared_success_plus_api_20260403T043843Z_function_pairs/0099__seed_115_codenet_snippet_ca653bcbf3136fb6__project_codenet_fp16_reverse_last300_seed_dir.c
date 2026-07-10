/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0099
 * Dataset record id: seed_115_codenet_snippet_ca653bcbf3136fb6
 * sample_id: seed_115_codenet_snippet_ca653bcbf3136fb6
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
float seed_fn_115_codenet_snip(const _Float16 *restrict h, int n, float *restrict dp) {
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
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_115_codenet_snip(const _Float16 *restrict h, int n, float *restrict dp) {
    int W = n + 1;
    float res = 0.0f;

    int total = W * W;
    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - idx));
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, vz, vl);
        idx += (int)vl;
    }
    dp[0] = 1.0f;

    for (int i = 1; i < n + 1; ++i) {
        float hi = (float)h[i - 1];
        float one_minus = 1.0f - hi;
        float *curr = dp + i * W;
        const float *prev = dp + (i - 1) * W;

        curr[0] = one_minus * prev[0];

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(i - j + 1));
            vfloat32m8_t vprev1 = __riscv_vle32_v_f32m8(prev + j - 1, vl);
            vfloat32m8_t vprev0 = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t t1 = __riscv_vfmul_vf_f32m8(vprev1, hi, vl);
            vfloat32m8_t t2 = __riscv_vfmul_vf_f32m8(vprev0, one_minus, vl);
            vfloat32m8_t vnew = __riscv_vfadd_vv_f32m8(t1, t2, vl);
            __riscv_vse32_v_f32m8(curr + j, vnew, vl);
            j += (int)vl;
        }
    }

    int start = (n / 2) + 1;
    int len = n - start + 1;
    if (len > 0) {
        const float *row = dp + n * W + start;
        size_t vlmax = __riscv_vsetvl_e32m8((size_t)len);
        vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

        int off = 0;
        while (off < len) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(len - off));
            vfloat32m8_t vrow = __riscv_vle32_v_f32m8(row + off, vl);
            vacc = __riscv_vfadd_vv_f32m8(vacc, vrow, vl);
            off += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(1);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
        size_t vlred = __riscv_vsetvl_e32m8(vlmax);
        vfloat32m1_t vres = __riscv_vfredosum_vs_f32m8_f32m1(vacc, vzero, vlred);
        res = __riscv_vfmv_f_s_f32m1_f32(vres);
    }
    return res;
}
