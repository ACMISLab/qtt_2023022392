/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0145
 * Dataset record id: seed_161_codenet_snippet_ec67bdbaf42bcd15
 * sample_id: seed_161_codenet_snippet_ec67bdbaf42bcd15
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
void seed_fn_161_codenet_snip(int n, const _Float16 *restrict head, const _Float16 *restrict tail, float *restrict dp, int ld) {
    dp[0 * ld + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float hi = (float)head[i];
        float ti = (float)tail[i];
        dp[i * ld + 0] = ti * dp[(i - 1) * ld + 0];
        for (int j = 1; j <= i; j++) {
            dp[i * ld + j] = hi * dp[(i - 1) * ld + (j - 1)] + ti * dp[(i - 1) * ld + j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_161_codenet_snip(int n, const _Float16 *restrict head, const _Float16 *restrict tail, float *restrict dp, int ld) {
    dp[0 * ld + 0] = 1.0f;
    for (int i = 1; i <= n; i++) {
        float hi = (float)head[i];
        float ti = (float)tail[i];
        float *cur = dp + (i * ld);
        const float *prev = dp + ((i - 1) * ld);
        cur[0] = ti * prev[0];

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(i - j + 1));
            vfloat32m1_t v_prev_jm1 = __riscv_vle32_v_f32m1(prev + (j - 1), vl);
            vfloat32m1_t v_prev_j = __riscv_vle32_v_f32m1(prev + j, vl);

            vfloat32m1_t t0 = __riscv_vfmul_vf_f32m1(v_prev_jm1, hi, vl);
            vfloat32m1_t t1 = __riscv_vfmul_vf_f32m1(v_prev_j, ti, vl);
            vfloat32m1_t v_out = __riscv_vfadd_vv_f32m1(t0, t1, vl);

            __riscv_vse32_v_f32m1(cur + j, v_out, vl);
            j += (int)vl;
        }
    }
}
