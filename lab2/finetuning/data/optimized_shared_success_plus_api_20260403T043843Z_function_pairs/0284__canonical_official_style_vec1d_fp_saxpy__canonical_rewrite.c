/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0284
 * Dataset record id: canonical::official_style_vec1d_fp_saxpy
 * sample_id: canonical::official_style_vec1d_fp_saxpy
 * split: train
 * source: canonical_rewrite
 * source_origin: rvv-intrinsic-doc inspired saxpy
 * profile_bucket: vec1d_fp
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
void saxpy_f32(float a, const float *x, float *y, int n)
{
    for (int i = 0; i < n; ++i) {
        y[i] = a * x[i] + y[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void saxpy_f32(float a, const float *x, float *y, int n)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(vy, a, vx, vl);
        __riscv_vse32_v_f32m1(y + i, vout, vl);
        i += (int)vl;
    }
}
