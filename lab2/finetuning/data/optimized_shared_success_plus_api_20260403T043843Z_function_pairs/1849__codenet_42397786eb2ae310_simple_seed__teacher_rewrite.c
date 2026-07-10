/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1849
 * Dataset record id: teacher::codenet_42397786eb2ae310_simple_seed::grounded_direct_v1
 * sample_id: codenet_42397786eb2ae310_simple_seed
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
double simple_seed(const float *restrict heights, int first, int second) {
    float topLevel = heights[first];
    double sum = 0.0;

    if (heights[first] > heights[second]) {
        topLevel = heights[second];
    }

    for (int i = first; i < second; ++i) {
        float diff = topLevel - heights[i];
        sum += (double)(diff > 0.0f ? diff : 0.0f);
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const float *restrict heights, int first, int second)
{
    float topLevel = heights[first];

    float h2 = heights[second];
    if (topLevel > h2) topLevel = h2;

    int count = second - first;
    if (count <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)count);
    vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    int i = first;
    while (i < second) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(second - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(heights + i, vl);
        vfloat32m1_t vtop = __riscv_vfmv_v_f_f32m1(topLevel, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vtop, vx, vl);
        vdiff = __riscv_vfmax_vf_f32m1(vdiff, 0.0f, vl);

        __riscv_vsetvl_e64m2(vl);
        vfloat64m2_t vdiff64 = __riscv_vfwcvt_f_f_v_f64m2(vdiff, vl);
        vsum = __riscv_vfadd_vv_f64m2(vsum, vdiff64, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
