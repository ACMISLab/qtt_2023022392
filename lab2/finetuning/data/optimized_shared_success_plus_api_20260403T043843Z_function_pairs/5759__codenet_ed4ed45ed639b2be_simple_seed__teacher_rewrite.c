/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5759
 * Dataset record id: teacher::codenet_ed4ed45ed639b2be_simple_seed::grounded_direct_v1
 * sample_id: codenet_ed4ed45ed639b2be_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void simple_seed_fp(float *x, int n, float a, float b, float *avg_out) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float t = x[i] * a + b;
        x[i] = t;
        sum += t;
    }
    float denom = (float)(n + (n == 0));
    *avg_out = sum / denom;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_fp(float *x, int n, float a, float b, float *avg_out)
{
    float sum = 0.0f;

    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        int i = 0;
        int vec_n = n - (n % (int)vlmax);
        while (i < vec_n) {
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vlmax);
            vfloat32m1_t vt = __riscv_vfmul_vf_f32m1(vx, a, vlmax);
            vt = __riscv_vfadd_vf_f32m1(vt, b, vlmax);
            __riscv_vse32_v_f32m1(x + i, vt, vlmax);
            vsum = __riscv_vfadd_vv_f32m1(vsum, vt, vlmax);
            i += (int)vlmax;
        }

        for (; i < n; ++i) {
            float t = x[i] * a + b;
            x[i] = t;
            sum += t;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
        float vec_sum = 0.0f;
        __riscv_vse32_v_f32m1(&vec_sum, vred, 1);
        sum += vec_sum;
    }

    float denom = (float)(n + (n == 0));
    *avg_out = sum / denom;
}
