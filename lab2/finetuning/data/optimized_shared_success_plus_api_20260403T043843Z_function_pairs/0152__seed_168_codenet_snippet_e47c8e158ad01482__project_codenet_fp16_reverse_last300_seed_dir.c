/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0152
 * Dataset record id: seed_168_codenet_snippet_e47c8e158ad01482
 * sample_id: seed_168_codenet_snippet_e47c8e158ad01482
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
float seed_fn_168_codenet_snip(int n, const _Float16 *restrict a, float *restrict dp, int ld) {
    if (n < 0 || ld <= 0) {
        return 0.0f;
    }
    for (int i = 0; i <= n; i++) {
        for (int j = 0; j < ld; j++) {
            dp[i * ld + j] = 0.0f;
        }
    }
    dp[0 * ld + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float pi = (float)a[i - 1];
        float ti = 1.0f - pi;
        int jmax = i;
        if (jmax >= ld) {
            jmax = ld - 1;
        }
        for (int j = 0; j <= jmax; j++) {
            if (j > 0) {
                dp[i * ld + j] += dp[(i - 1) * ld + (j - 1)] * pi;
            }
            dp[i * ld + j] += dp[(i - 1) * ld + j] * ti;
        }
    }
    int upper = n;
    if (upper >= ld) {
        upper = ld - 1;
    }
    float ans = 0.0f;
    for (int j = n / 2 + 1; j <= upper; j++) {
        ans += dp[n * ld + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float seed_fn_168_codenet_snip(int n, const _Float16 *restrict a, float *restrict dp, int ld) {
    if (n < 0 || ld <= 0) {
        return 0.0f;
    }

    size_t total = ((size_t)n + 1) * (size_t)ld;
    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - idx);
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, vz, vl);
        idx += vl;
    }

    dp[0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float pi = (float)a[i - 1];
        float ti = 1.0f - pi;
        float *prev = dp + (size_t)(i - 1) * (size_t)ld;
        float *cur = dp + (size_t)i * (size_t)ld;

        int jmax = i;
        if (jmax >= ld) {
            jmax = ld - 1;
        }

        cur[0] = prev[0] * ti;
        int j = 1;
        while (j <= jmax) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(jmax - j + 1));
            vfloat32m8_t v_prev = __riscv_vle32_v_f32m8(prev + j, vl);
            vfloat32m8_t v_prevm1 = __riscv_vle32_v_f32m8(prev + (j - 1), vl);
            vfloat32m8_t v = __riscv_vfmul_vf_f32m8(v_prev, ti, vl);
            v = __riscv_vfmacc_vf_f32m8(v, pi, v_prevm1, vl);
            __riscv_vse32_v_f32m8(cur + j, v, vl);
            j += (int)vl;
        }
    }

    int upper = n;
    if (upper >= ld) {
        upper = ld - 1;
    }

    int start = n / 2 + 1;
    if (start > upper) {
        return 0.0f;
    }

    float *last = dp + (size_t)n * (size_t)ld;
    size_t len = (size_t)(upper - start + 1);
    size_t vlmax = __riscv_vsetvl_e32m8(len);
    vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

    int j = start;
    while (j <= upper) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(upper - j + 1));
        vfloat32m8_t v = __riscv_vle32_v_f32m8(last + j, vl);
        vacc = __riscv_vfadd_vv_f32m8(vacc, v, vl);
        j += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m8_f32m1(vacc, vzero, vlmax);
    float ans;
    __riscv_vse32_v_f32m1(&ans, vsum, 1);
    return ans;
}
