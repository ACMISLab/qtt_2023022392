/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0843
 * Dataset record id: teacher::codenet_13b50c31d090cb98_simple_seed::grounded_direct_v1
 * sample_id: codenet_13b50c31d090cb98_simple_seed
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
double rvv_simple_seed_fp_v1(float *restrict vMax, int End)
{
    if (End <= 0) return 0.0;

    for (int t = 1; t < End; ++t) {
        float cand = vMax[t - 1] + 1.0f;
        vMax[t] = (vMax[t] < cand) ? vMax[t] : cand;
    }

    for (int t = End - 2; t >= 1; --t) {
        float cand = vMax[t + 1] + 1.0f;
        vMax[t] = (vMax[t] < cand) ? vMax[t] : cand;
    }

    double ans = 0.0;
    for (int t = 0; t < End; ++t) {
        ans += (double)vMax[t];
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(float *restrict vMax, int End)
{
    if (End <= 0) return 0.0;

    for (int t = 1; t < End; ++t) {
        float cand = vMax[t - 1] + 1.0f;
        float cur = vMax[t];
        vMax[t] = (cur < cand) ? cur : cand;
    }

    for (int t = End - 2; t >= 1; --t) {
        float cand = vMax[t + 1] + 1.0f;
        float cur = vMax[t];
        vMax[t] = (cur < cand) ? cur : cand;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)End);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < End; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(End - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(vMax + i, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vx, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    float sum = 0.0f;
    __riscv_vse32_v_f32m1(&sum, vred, 1);
    return (double)sum;
}
