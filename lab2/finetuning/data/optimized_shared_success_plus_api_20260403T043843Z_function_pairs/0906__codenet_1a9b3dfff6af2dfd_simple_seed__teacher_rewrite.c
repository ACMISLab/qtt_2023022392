/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0906
 * Dataset record id: teacher::codenet_1a9b3dfff6af2dfd_simple_seed::grounded_direct_v1
 * sample_id: codenet_1a9b3dfff6af2dfd_simple_seed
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
void mean_and_mean_square_f32(const float *restrict s, int n, float *restrict mu_1, float *restrict mu_2) {
    float sum = 0.0f;
    float sumsq = 0.0f;

    for (int i = 0; i < n; ++i) {
        float x = s[i];
        sum += x;
        sumsq += x * x;
    }

    float inv_n = 1.0f / (float)n;
    *mu_1 = sum * inv_n;
    *mu_2 = sumsq * inv_n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mean_and_mean_square_f32(const float *restrict s, int n, float *restrict mu_1, float *restrict mu_2)
{
    float sum = 0.0f;
    float sumsq = 0.0f;

    if (n > 0) {
        const size_t vlmax = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vsumsq = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(s + i, vlmax);
            vsum = __riscv_vfadd_vv_f32m1(vsum, vx, vlmax);
            vsumsq = __riscv_vfmacc_vv_f32m1(vsumsq, vx, vx, vlmax);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax));
        sumsq = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsumsq, vzero, vlmax));

        for (; i < n; ++i) {
            float x = s[i];
            sum += x;
            sumsq += x * x;
        }
    }

    float inv_n = 1.0f / (float)n;
    *mu_1 = sum * inv_n;
    *mu_2 = sumsq * inv_n;
}
