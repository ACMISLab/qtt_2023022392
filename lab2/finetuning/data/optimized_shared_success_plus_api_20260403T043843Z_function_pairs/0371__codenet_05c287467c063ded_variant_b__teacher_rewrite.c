/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0371
 * Dataset record id: teacher::codenet_05c287467c063ded_variant_b::grounded_direct_v1
 * sample_id: codenet_05c287467c063ded_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
double integrate_height_map(const float *h, int rows, int cols, int stride, int dr, int dc)
{
    if (h == 0 || rows <= 1 || cols <= 1 || stride < cols || dr <= 0 || dc <= 0) {
        return 0.0;
    }

    double sum = 0.0;
    for (int r = dr; r < rows; r += dr) {
        const float *upper = h + (r - dr) * stride;
        const float *lower = h + r * stride;
        for (int c = dc; c < cols; c += dc) {
            float corners = upper[c - dc] + upper[c] + lower[c - dc] + lower[c];
            sum += 0.25 * (double)corners * (double)(dr * dc);
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double integrate_height_map(const float *h, int rows, int cols, int stride, int dr, int dc)
{
    if (h == 0 || rows <= 1 || cols <= 1 || stride < cols || dr <= 0 || dc <= 0) {
        return 0.0;
    }

    double sum = 0.0;
    const int col_steps = (cols - 1) / dc;
    const ptrdiff_t byte_stride = (ptrdiff_t)dc * (ptrdiff_t)sizeof(float);
    const double cell_scale = 0.25 * (double)(dr * dc);

    for (int r = dr; r < rows; r += dr) {
        const float *upper = h + (r - dr) * stride;
        const float *lower = h + r * stride;
        int k = 0;

        while (k < col_steps) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(col_steps - k));

            const float *u0p = upper + k * dc;
            const float *u1p = upper + (k + 1) * dc;
            const float *l0p = lower + k * dc;
            const float *l1p = lower + (k + 1) * dc;

            vfloat32mf2_t u0 = __riscv_vlse32_v_f32mf2(u0p, byte_stride, vl);
            vfloat32mf2_t u1 = __riscv_vlse32_v_f32mf2(u1p, byte_stride, vl);
            vfloat32mf2_t l0 = __riscv_vlse32_v_f32mf2(l0p, byte_stride, vl);
            vfloat32mf2_t l1 = __riscv_vlse32_v_f32mf2(l1p, byte_stride, vl);

            vfloat32mf2_t corners32 = __riscv_vfadd_vv_f32mf2(u0, u1, vl);
            corners32 = __riscv_vfadd_vv_f32mf2(corners32, l0, vl);
            corners32 = __riscv_vfadd_vv_f32mf2(corners32, l1, vl);

            vfloat64m1_t corners64 = __riscv_vfwcvt_f_f_v_f64m1(corners32, vl);
            vfloat64m1_t vterm = __riscv_vfmul_vf_f64m1(corners64, cell_scale, vl);
            vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(sum, vl);
            vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vterm, vinit, vl);
            double tmp[1];
            __riscv_vse64_v_f64m1(tmp, vred, 1);
            sum = tmp[0];

            k += (int)vl;
        }
    }

    return sum;
}
