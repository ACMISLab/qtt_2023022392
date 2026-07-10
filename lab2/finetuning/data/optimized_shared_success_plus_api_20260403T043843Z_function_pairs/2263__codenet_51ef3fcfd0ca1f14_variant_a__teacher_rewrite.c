/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2263
 * Dataset record id: teacher::codenet_51ef3fcfd0ca1f14_variant_a::grounded_direct_v1
 * sample_id: codenet_51ef3fcfd0ca1f14_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
double strided_affine_reduce(const float *input, float *state, int n, int stride,
                             unsigned int repeat, float scale, float shift)
{
    if (input == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    int i = 0;
    while (i < n) {
        int idx = i * stride;
        state[idx] = input[idx];
        i++;
    }

    float block_scale = scale;
    float block_shift = shift;
    unsigned int steps = repeat;
    double total = 0.0;

    while (steps > 0u) {
        if ((steps & 1u) != 0u) {
            i = 0;
            while (i < n) {
                int idx = i * stride;
                float candidate = state[idx] * block_scale + block_shift;

                if (candidate > state[idx]) {
                    state[idx] = candidate;
                } else {
                    state[idx] = 0.5f * (state[idx] + candidate);
                }

                total += (double)state[idx];
                i++;
            }
        }

        block_shift = block_shift * (1.0f + block_scale);
        block_scale = block_scale * block_scale;
        steps >>= 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double strided_affine_reduce(const float *input, float *state, int n, int stride, unsigned int repeat, float scale, float shift)
{
    if (input == 0 || state == 0 || n <= 0 || stride <= 0) {
        return 0.0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vin = __riscv_vlse32_v_f32m1(input + i * stride, byte_stride, vl);
        __riscv_vsse32_v_f32m1(state + i * stride, byte_stride, vin, vl);
        i += (int)vl;
    }

    float block_scale = scale;
    float block_shift = shift;
    unsigned int steps = repeat;
    double total = 0.0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    while (steps > 0u) {
        if ((steps & 1u) != 0u) {
            vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

            i = 0;
            while (i < n) {
                size_t remaining = (size_t)(n - i);
                vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

                float *base = state + (ptrdiff_t)i * (ptrdiff_t)stride;
                vfloat32m1_t vs = __riscv_vlse32_v_f32m1_m(m, base, byte_stride, vlmax);
                vfloat32m1_t vc =
                    __riscv_vfadd_vf_f32m1(__riscv_vfmul_vf_f32m1(vs, block_scale, vlmax), block_shift, vlmax);
                vbool32_t m_gt = __riscv_vmfgt_vv_f32m1_b32(vc, vs, vlmax);
                vfloat32m1_t vavg = __riscv_vfmul_vf_f32m1(__riscv_vfadd_vv_f32m1(vs, vc, vlmax), 0.5f, vlmax);
                vfloat32m1_t vout = __riscv_vfadd_vv_f32m1_m(m_gt, vavg, __riscv_vfsub_vv_f32m1(vc, vavg, vlmax), vlmax);

                __riscv_vsse32_v_f32m1_m(m, base, byte_stride, vout, vlmax);

                vfloat64m2_t vout64 = __riscv_vfwcvt_f_f_v_f64m2(vout, vlmax);
                vsum = __riscv_vfadd_vv_f64m2_m(m, vsum, vout64, vlmax);

                i += (int)vlmax;
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vlmax);
            total += __riscv_vfmv_f_s_f64m1_f64(vred);
        }

        block_shift = block_shift * (1.0f + block_scale);
        block_scale = block_scale * block_scale;
        steps >>= 1;
    }

    return total;
}
