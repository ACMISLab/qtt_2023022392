/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5893
 * Dataset record id: teacher::codenet_f98a4f4a2bc8725b_simple_seed::grounded_direct_v1
 * sample_id: codenet_f98a4f4a2bc8725b_simple_seed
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
float simple_affine_relu_f32(float *out, const float *in, int n, float scale, float bias) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        float x = in[i] * scale + bias;
        float y = x > 0.0f ? x : 0.0f;
        out[i] = y;
        sum += y;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_affine_relu_f32(float *out, const float *in, int n, float scale, float bias)
{
    if (n <= 0) return 0.0f;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t vtmp = __riscv_vfmul_vf_f32m1(vx, scale, vl);
        vtmp = __riscv_vfadd_vf_f32m1(vtmp, bias, vl);
        vfloat32m1_t vy = __riscv_vfmax_vf_f32m1(vtmp, 0.0f, vl);
        __riscv_vse32_v_f32m1(out + i, vy, vl);

        vsum = __riscv_vfadd_vv_f32m1(vsum, vy, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    float sum = 0.0f;
    __riscv_vse32_v_f32m1(&sum, vred, 1);
    return sum;
}
