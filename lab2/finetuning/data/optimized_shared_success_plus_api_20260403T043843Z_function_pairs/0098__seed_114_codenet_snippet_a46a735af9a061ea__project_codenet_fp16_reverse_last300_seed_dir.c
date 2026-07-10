/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0098
 * Dataset record id: seed_114_codenet_snippet_a46a735af9a061ea
 * sample_id: seed_114_codenet_snippet_a46a735af9a061ea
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
void seed_fn_114_codenet_snip(const _Float16 *restrict ph, int n, float *restrict dp) {
    int i;
    int j;
    for (j = 0; j <= n; ++j) {
        dp[j] = 0.0f;
    }
    dp[0] = 1.0f;

    for (i = 0; i < n; ++i) {
        float pi = (float)ph[i];
        for (j = i + 1; j >= 0; --j) {
            if (j == 0) {
                dp[j] = dp[j] * (1.0f - pi);
            } else {
                dp[j] = dp[j - 1] * pi + dp[j] * (1.0f - pi);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_114_codenet_snip(const _Float16 *restrict ph, int n, float *restrict dp) {
    const int len = n + 1;
    int idx = 0;
    while (idx < len) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(len - idx));
        vfloat32m8_t vz = __riscv_vfmv_v_f_f32m8(0.0f, vl);
        __riscv_vse32_v_f32m8(dp + idx, vz, vl);
        idx += (int)vl;
    }
    dp[0] = 1.0f;

    for (int i = 0; i < n; ++i) {
        float pi = (float)ph[i];
        float one_minus = 1.0f - pi;

        int j = i + 1;
        while (j > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)j);
            int start = j - (int)vl + 1;

            vfloat32m8_t vcur = __riscv_vle32_v_f32m8(dp + start, vl);
            vfloat32m8_t vprev = __riscv_vle32_v_f32m8(dp + start - 1, vl);
            vfloat32m8_t t1 = __riscv_vfmul_vf_f32m8(vprev, pi, vl);
            vfloat32m8_t t2 = __riscv_vfmul_vf_f32m8(vcur, one_minus, vl);
            vfloat32m8_t vnew = __riscv_vfadd_vv_f32m8(t1, t2, vl);
            __riscv_vse32_v_f32m8(dp + start, vnew, vl);

            j = start - 1;
        }

        dp[0] = dp[0] * one_minus;
    }
}
