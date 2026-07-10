/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0103
 * Dataset record id: seed_119_codenet_snippet_cd4fbe2b78745c27
 * sample_id: seed_119_codenet_snippet_cd4fbe2b78745c27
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
void seed_fn_119_codenet_snip(const _Float16 *restrict p_in, int n, float *restrict dp) {
    int stride = n + 2;
    int i;
    int curr;

    if (n <= 0) {
        return;
    }

    for (i = 0; i < n * stride; ++i) {
        dp[i] = 0.0f;
    }

    dp[0 * stride + 0] = 1.0f - (float)p_in[0];
    dp[0 * stride + 1] = (float)p_in[0];

    for (curr = 1; curr < n; ++curr) {
        float pc = (float)p_in[curr];
        for (i = 0; i <= curr + 1; ++i) {
            if (i > 0) {
                dp[curr * stride + i] += dp[(curr - 1) * stride + (i - 1)] * pc;
            }
            dp[curr * stride + i] += dp[(curr - 1) * stride + i] * (1.0f - pc);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_119_codenet_snip(const _Float16 *restrict p_in, int n, float *restrict dp) {
    int stride = n + 2;
    if (n <= 0) {
        return;
    }

    int total = n * stride;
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

    dp[0 * stride + 0] = 1.0f - (float)p_in[0];
    dp[0 * stride + 1] = (float)p_in[0];

    for (int curr = 1; curr < n; ++curr) {
        float pc = (float)p_in[curr];
        float pcm1 = 1.0f - pc;
        float *curr_row = dp + (size_t)curr * (size_t)stride;
        float *prev_row = dp + (size_t)(curr - 1) * (size_t)stride;

        curr_row[0] = prev_row[0] * pcm1;

        int i = 1;
        while (i <= curr + 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(curr + 2 - i));
            vfloat32m1_t vprev_im1 = __riscv_vle32_v_f32m1(prev_row + (i - 1), vl);
            vfloat32m1_t vprev_i = __riscv_vle32_v_f32m1(prev_row + i, vl);

            vfloat32m1_t vres = __riscv_vfmul_vf_f32m1(vprev_im1, pc, vl);
            vfloat32m1_t vterm2 = __riscv_vfmul_vf_f32m1(vprev_i, pcm1, vl);
            vres = __riscv_vfadd_vv_f32m1(vres, vterm2, vl);

            __riscv_vse32_v_f32m1(curr_row + i, vres, vl);
            i += (int)vl;
        }
    }
}
