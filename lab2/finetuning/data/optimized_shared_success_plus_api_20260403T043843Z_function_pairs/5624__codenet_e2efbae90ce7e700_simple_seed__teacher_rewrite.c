/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5624
 * Dataset record id: teacher::codenet_e2efbae90ce7e700_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2efbae90ce7e700_simple_seed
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
float affine_transform_energy(const float *x, float *y, int n, float scale, float bias) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = x[i] * scale + bias;
        y[i] = v;
        sum += v * v;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float affine_transform_energy(const float *x, float *y, int n, float scale, float bias)
{
    if (n <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t v = __riscv_vfmul_vf_f32m1(vx, scale, vl);
        v = __riscv_vfadd_vf_f32m1(v, bias, vl);
        __riscv_vse32_v_f32m1(y + i, v, vl);

        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(v, v, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vsq, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float sum;
    __riscv_vse32_v_f32m1(&sum, vred, (size_t)1);
    return sum;
}
