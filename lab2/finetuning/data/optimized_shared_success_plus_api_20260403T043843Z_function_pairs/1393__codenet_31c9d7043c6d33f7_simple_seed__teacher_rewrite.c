/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1393
 * Dataset record id: teacher::codenet_31c9d7043c6d33f7_simple_seed::grounded_direct_v1
 * sample_id: codenet_31c9d7043c6d33f7_simple_seed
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
double max_abs_diff_f32(const float *restrict x, const float *restrict y, int n)
{
    float max = -1.0f;
    for (int i = 0; i < n; ++i) {
        float d = x[i] - y[i];
        d = (d < 0.0f) ? -d : d;
        max = (d > max) ? d : max;
    }
    return (double)max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_abs_diff_f32(const float *restrict x, const float *restrict y, int n)
{
    float max = -1.0f;
    if (n <= 0) {
        return (double)max;
    }

    size_t len = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(len);
    vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(max, vlmax);

    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e32m1(len - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vy, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vl);
        vmax = __riscv_vfmax_vv_f32m1(vmax, vabs, vl);
        i += vl;
    }

    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(max, 1);
    vfloat32m1_t vred = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vinit, vlmax);
    __riscv_vse32_v_f32m1(&max, vred, 1);

    return (double)max;
}
