/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3980
 * Dataset record id: teacher::codenet_98971cdbab19f6ca_variant_a::grounded_direct_v1
 * sample_id: codenet_98971cdbab19f6ca_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
float blend_clip_sum_strided(float *state, const float *samples, int n, int stride, float gain, float low, float high) {
    float sum = 0.0f;
    if (n <= 0 || stride <= 0) {
        return 0.0f;
    }

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        float v = state[idx] + samples[idx] * gain;

        if (v < low) {
            v = low;
        } else if (v > high) {
            v = high;
        }

        state[idx] = v;
        sum += v;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float blend_clip_sum_strided(float *state, const float *samples, int n, int stride, float gain, float low, float high)
{
    if (n <= 0 || stride <= 0) {
        return 0.0f;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const float *s_state = state + (ptrdiff_t)i * stride;
        const float *s_samples = samples + (ptrdiff_t)i * stride;

        vfloat32m1_t vstate = __riscv_vlse32_v_f32m1(s_state, byte_stride, vl);
        vfloat32m1_t vsamp = __riscv_vlse32_v_f32m1(s_samples, byte_stride, vl);
        vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vsamp, gain, vl);
        vfloat32m1_t vnew = __riscv_vfadd_vv_f32m1(vstate, vscaled, vl);
        vnew = __riscv_vfmax_vf_f32m1(vnew, low, vl);
        vnew = __riscv_vfmin_vf_f32m1(vnew, high, vl);
        __riscv_vsse32_v_f32m1(state + (ptrdiff_t)i * stride, byte_stride, vnew, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vnew, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    float sum;
    __riscv_vse32_v_f32m1(&sum, vred, 1);
    return sum;
}
