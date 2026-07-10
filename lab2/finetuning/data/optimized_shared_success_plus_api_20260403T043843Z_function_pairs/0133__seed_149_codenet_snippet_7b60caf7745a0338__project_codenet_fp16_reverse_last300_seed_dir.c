/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0133
 * Dataset record id: seed_149_codenet_snippet_7b60caf7745a0338
 * sample_id: seed_149_codenet_snippet_7b60caf7745a0338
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
float seed_fn_149_codenet_snip(int n, const _Float16 *restrict a) {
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
    for (int i = 1; i <= n; i++) {
        float ai = (float)a[i - 1];
        dp[i][i] = dp[i - 1][i - 1] * ai;
        for (int j = i - 1; j >= 0; j--) {
            if (j == 0) {
                dp[i][j] = dp[i - 1][j] * (1.0f - ai);
            } else {
                dp[i][j] = dp[i - 1][j] * (1.0f - ai) + dp[i - 1][j - 1] * ai;
            }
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
float seed_fn_149_codenet_snip(int n, const _Float16 *restrict a) {
    if (n <= 0) {
        return 0.0f;
    }
    float dp0[n + 1];
    float dp1[n + 1];
    for (int j = 0; j <= n; ++j) {
        dp0[j] = 0.0f;
    }
    dp0[0] = 1.0f;

    float *dp_prev = dp0;
    float *dp_cur = dp1;
    for (int i = 1; i <= n; ++i) {
        const float pi = (float)a[i - 1];
        const float q = 1.0f - pi;

        dp_cur[0] = q * dp_prev[0];

        int j = 1;
        const int j_end = i;
        while (j <= j_end) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j + 1));
            const vfloat32m1_t v_prev = __riscv_vle32_v_f32m1(&dp_prev[j], vl);
            const vfloat32m1_t v_prev_m1 = __riscv_vle32_v_f32m1(&dp_prev[j - 1], vl);
            const vfloat32m1_t v0 = __riscv_vfmul_vf_f32m1(v_prev, q, vl);
            const vfloat32m1_t v1 = __riscv_vfmul_vf_f32m1(v_prev_m1, pi, vl);
            const vfloat32m1_t v_out = __riscv_vfadd_vv_f32m1(v0, v1, vl);
            __riscv_vse32_v_f32m1(&dp_cur[j], v_out, vl);
            j += (int)vl;
        }
        if (i < n) {
            dp_cur[i + 1] = 0.0f;
        }

        float *tmp = dp_prev;
        dp_prev = dp_cur;
        dp_cur = tmp;
    }

    const int start = (n / 2) + 1;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t v_acc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    for (int j = start; j <= n;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j + 1));
        const vfloat32m1_t v = __riscv_vle32_v_f32m1(&dp_prev[j], vl);
        v_acc = __riscv_vfadd_vv_f32m1(v_acc, v, vl);
        j += (int)vl;
    }
    vlmax = __riscv_vsetvlmax_e32m1();
    const vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    const vfloat32m1_t v_sum = __riscv_vfredusum_vs_f32m1_f32m1(v_acc, v_zero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(v_sum);
}
