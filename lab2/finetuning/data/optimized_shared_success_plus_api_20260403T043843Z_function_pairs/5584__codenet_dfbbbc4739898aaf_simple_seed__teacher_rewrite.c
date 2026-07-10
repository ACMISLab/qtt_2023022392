/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5584
 * Dataset record id: teacher::codenet_dfbbbc4739898aaf_simple_seed::grounded_direct_v1
 * sample_id: codenet_dfbbbc4739898aaf_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(int n, float x, float y,
                                           float *restrict arr_xy,
                                           int *restrict arr1,
                                           double *restrict fact_out)
{
    double fact = 1.0;

    if (n <= 0) {
        if (fact_out) *fact_out = 1.0;
        return;
    }

    for (int i = 0; i < n; ++i) {
        int j = i << 1;
        arr_xy[j + 0] = x;
        arr_xy[j + 1] = y;
        arr1[i] = i;
        fact *= (double)(i + 1);
    }

    if (fact_out) *fact_out = fact;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(int n, float x, float y, float *restrict arr_xy, int *restrict arr1, double *restrict fact_out)
{
    double fact = 1.0;

    if (n <= 0) {
        if (fact_out) *fact_out = 1.0;
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)(2 * sizeof(float));
    float *out0 = arr_xy;
    float *out1 = arr_xy + 1;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vfmv_v_f_f32m1(x, vl);
        vfloat32m1_t vy = __riscv_vfmv_v_f_f32m1(y, vl);
        __riscv_vsse32_v_f32m1(out0, stride_bytes, vx, vl);
        __riscv_vsse32_v_f32m1(out1, stride_bytes, vy, vl);
        out0 += (ptrdiff_t)(vl * 2);
        out1 += (ptrdiff_t)(vl * 2);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        arr1[i] = i;
        fact *= (double)(i + 1);
    }

    if (fact_out) *fact_out = fact;
}
