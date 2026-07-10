/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0147
 * Dataset record id: seed_163_codenet_snippet_7023802db5fbb59c
 * sample_id: seed_163_codenet_snippet_7023802db5fbb59c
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
void seed_fn_163_codenet_snip(int n, const _Float16 *restrict heads, const _Float16 *restrict tails, float *restrict dp, int ld) {
    for (int col = 2; col <= n; col++) {
        int row = 1;
        float h = (float)heads[col];
        float t = (float)tails[col];
        while (row < col) {
            dp[row * ld + col] = dp[(row - 1) * ld + (col - 1)] * h + dp[row * ld + (col - 1)] * t;
            row++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void seed_fn_163_codenet_snip(int n, const _Float16 *restrict heads, const _Float16 *restrict tails, float *restrict dp, int ld) {
    if (ld <= n) {
        for (int col = 2; col <= n; col++) {
            float h = (float)heads[col];
            float t = (float)tails[col];
            for (int row = 1; row < col; row++) {
                dp[row * ld + col] = dp[(row - 1) * ld + (col - 1)] * h + dp[row * ld + (col - 1)] * t;
            }
        }
        return;
    }

    ptrdiff_t stride = (ptrdiff_t)ld * (ptrdiff_t)sizeof(float);
    for (int col = 2; col <= n; col++) {
        float h = (float)heads[col];
        float t = (float)tails[col];

        int row = 1;
        while (row < col) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(col - row));

            const float *base_a = dp + (size_t)(row - 1) * (size_t)ld + (size_t)(col - 1);
            const float *base_b = dp + (size_t)row * (size_t)ld + (size_t)(col - 1);
            float *base_out = dp + (size_t)row * (size_t)ld + (size_t)col;

            vfloat32m8_t va = __riscv_vlse32_v_f32m8(base_a, stride, vl);
            vfloat32m8_t vb = __riscv_vlse32_v_f32m8(base_b, stride, vl);

            vfloat32m8_t vh = __riscv_vfmul_vf_f32m8(va, h, vl);
            vfloat32m8_t vt = __riscv_vfmul_vf_f32m8(vb, t, vl);
            vfloat32m8_t vres = __riscv_vfadd_vv_f32m8(vh, vt, vl);

            __riscv_vsse32_v_f32m8(base_out, stride, vres, vl);
            row += (int)vl;
        }
    }
}
