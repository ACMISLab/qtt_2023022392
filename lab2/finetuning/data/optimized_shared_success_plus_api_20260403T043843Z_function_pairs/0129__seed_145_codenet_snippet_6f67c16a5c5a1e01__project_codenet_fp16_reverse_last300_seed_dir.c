/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0129
 * Dataset record id: seed_145_codenet_snippet_6f67c16a5c5a1e01
 * sample_id: seed_145_codenet_snippet_6f67c16a5c5a1e01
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
float seed_fn_145_codenet_snip(int n, const _Float16 *restrict p) {
    if (n <= 0) {
        return 0.0f;
    }
    float dp[n + 1][n + 1];
    for (int i = 0; i <= n; i++) {
        for (int j = 0; j <= n; j++) {
            dp[i][j] = 0.0f;
        }
    }
    dp[0][0] = 1.0f;
    if (n >= 1) {
        float p0 = (float)p[0];
        dp[1][0] = 1.0f - p0;
        dp[1][1] = p0;
    }
    for (int i = 2; i <= n; i++) {
        float pi = (float)p[i - 1];
        dp[i][0] = (1.0f - pi) * dp[i - 1][0];
        for (int j = 1; j <= i; j++) {
            dp[i][j] = pi * dp[i - 1][j - 1] + (1.0f - pi) * dp[i - 1][j];
        }
    }
    float sum = 0.0f;
    for (int j = n; j > n / 2; j--) {
        sum += dp[n][j];
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_145_codenet_snip(int n, const _Float16 *restrict p) {
    if (n <= 0) {
        return 0.0f;
    }
    float dp[n + 1];
    memset(dp, 0, (size_t)(n + 1) * sizeof(float));
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        const float pi = (float)p[i];
        const float qi = 1.0f - pi;

        int j = i + 1;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)j);
            int idx = j - (int)vl + 1;

            vfloat32m8_t vdp = __riscv_vle32_v_f32m8(&dp[idx], vl);
            vfloat32m8_t vprev = __riscv_vle32_v_f32m8(&dp[idx - 1], vl);
            vfloat32m8_t vmul0 = __riscv_vfmul_vf_f32m8(vdp, qi, vl);
            vfloat32m8_t vmul1 = __riscv_vfmul_vf_f32m8(vprev, pi, vl);
            vfloat32m8_t vnew = __riscv_vfadd_vv_f32m8(vmul0, vmul1, vl);
            __riscv_vse32_v_f32m8(&dp[idx], vnew, vl);

            j -= (int)vl;
        }

        dp[0] *= qi;
    }

    const int start = (n / 2) + 1;
    int remaining = n - start + 1;

    size_t vlmax = __riscv_vsetvl_e32m8((size_t)-1);
    vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    const float *ptr = dp + start;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
        vfloat32m8_t v = __riscv_vle32_v_f32m8(ptr, vl);
        vacc = __riscv_vfadd_vv_f32m8(vacc, v, vl);
        ptr += vl;
        remaining -= (int)vl;
    }

    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vacc, v0, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vsum);
}
