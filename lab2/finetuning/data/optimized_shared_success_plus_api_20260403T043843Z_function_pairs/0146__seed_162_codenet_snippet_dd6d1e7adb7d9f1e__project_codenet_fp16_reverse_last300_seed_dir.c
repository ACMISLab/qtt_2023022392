/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0146
 * Dataset record id: seed_162_codenet_snippet_dd6d1e7adb7d9f1e
 * sample_id: seed_162_codenet_snippet_dd6d1e7adb7d9f1e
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
float seed_fn_162_codenet_snip(int n, const _Float16 *restrict head, const _Float16 *restrict tail, float *restrict dp, int ld) {
    if (n < 0 || ld <= 0) {
        return 0.0f;
    }
    for (int i = 0; i <= n; i++) {
        for (int j = 0; j <= n && j < ld; j++) {
            dp[i * ld + j] = 0.0f;
        }
    }
    dp[0 * ld + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float hi = (float)head[i];
        float ti = (float)tail[i];
        dp[i * ld + 0] = ti * dp[(i - 1) * ld + 0];
        for (int j = 1; j <= i && j < ld; j++) {
            dp[i * ld + j] = hi * dp[(i - 1) * ld + (j - 1)] + ti * dp[(i - 1) * ld + j];
        }
    }
    float ans = 0.0f;
    for (int i = n / 2 + 1; i <= n && i < ld; i++) {
        ans += dp[n * ld + i];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_162_codenet_snip(int n, const _Float16 *restrict head, const _Float16 *restrict tail, float *restrict dp, int ld) {
    if (n < 0 || ld <= 0) {
        return 0.0f;
    }

    int init_len = n + 1;
    if (init_len > ld) {
        init_len = ld;
    }
    for (int i = 0; i <= n; i++) {
        float *row = dp + (size_t)i * (size_t)ld;
        int j = 0;
        while (j < init_len) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(init_len - j));
            vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            __riscv_vse32_v_f32m8(row + j, vz, vl);
            j += (int)vl;
        }
    }

    dp[0 * ld + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float hi = (float)head[i];
        float ti = (float)tail[i];

        float *dp_curr = dp + (size_t)i * (size_t)ld;
        const float *dp_prev = dp + (size_t)(i - 1) * (size_t)ld;

        dp_curr[0] = ti * dp_prev[0];

        int j_end = i;
        if (j_end >= ld) {
            j_end = ld - 1;
        }

        int j = 1;
        while (j <= j_end) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(j_end - j + 1));

            vfloat32m8_t vprev_left = __riscv_vle32_v_f32m8(dp_prev + (j - 1), vl);
            vfloat32m8_t vprev_right = __riscv_vle32_v_f32m8(dp_prev + j, vl);

            vfloat32m8_t vhi = __riscv_vfmul_vf_f32m8(vprev_left, hi, vl);
            vfloat32m8_t vti = __riscv_vfmul_vf_f32m8(vprev_right, ti, vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vhi, vti, vl);

            __riscv_vse32_v_f32m8(dp_curr + j, vres, vl);
            j += (int)vl;
        }
    }

    int start = n / 2 + 1;
    int end = n;
    if (end >= ld) {
        end = ld - 1;
    }
    if (start > end) {
        return 0.0f;
    }

    const float *row = dp + (size_t)n * (size_t)ld + (size_t)start;
    size_t len = (size_t)(end - start + 1);

    size_t vlmax = __riscv_vsetvl_e32m8(len);
    vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    size_t idx = 0;
    size_t remaining = len;
    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m8(remaining);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(row + idx, vl);
        vacc = __riscv_vfadd_vv_f32m8(vacc, v, vl);
        idx += vl;
        remaining -= vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vsum);
}
