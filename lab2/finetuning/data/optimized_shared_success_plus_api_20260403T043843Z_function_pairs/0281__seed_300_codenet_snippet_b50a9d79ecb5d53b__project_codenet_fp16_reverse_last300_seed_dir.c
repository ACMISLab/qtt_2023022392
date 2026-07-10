/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0281
 * Dataset record id: seed_300_codenet_snippet_b50a9d79ecb5d53b
 * sample_id: seed_300_codenet_snippet_b50a9d79ecb5d53b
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
float seed_fn_300_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float dx = (float)x[i] - (float)y[i];
        float adx = dx < 0.0f ? -dx : dx;
        sum += adx;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>

float seed_fn_300_codenet_snip(const _Float16 *restrict x, const _Float16 *restrict y, int n) {
    float sum = 0.0f;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        const _Float16 *x_ptr = x;
        const _Float16 *y_ptr = y;
        size_t remaining = (size_t)n;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e16mf2(remaining);
            vfloat16mf2_t vx16 = __riscv_vle16_v_f16mf2(x_ptr, vl);
            vfloat16mf2_t vy16 = __riscv_vle16_v_f16mf2(y_ptr, vl);
            vfloat32m1_t vx = __riscv_vfwcvt_f_f_v_f32m1(vx16, vl);
            vfloat32m1_t vy = __riscv_vfwcvt_f_f_v_f32m1(vy16, vl);

            vfloat32m1_t vdx = __riscv_vfsub_vv_f32m1(vx, vy, vl);
            vfloat32m1_t vabsdx = __riscv_vfabs_v_f32m1(vdx, vl);
            vsum = __riscv_vfadd_vv_f32m1_tu(vsum, vsum, vabsdx, vl);

            x_ptr += vl;
            y_ptr += vl;
            remaining -= vl;
        }

        vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vinit, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    }
    return sum;
}
