/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3988
 * Dataset record id: teacher::codenet_9934fe315c112c49_variant_a::grounded_direct_v1
 * sample_id: codenet_9934fe315c112c49_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
double update_strided_buffer(const float *input, const float *delta, float *buffer, int length, int stride, float alpha, float momentum, float clamp) {
    double energy = 0.0;
    if (length <= 0 || stride <= 0) {
        return 0.0;
    }

    for (int i = 0; i < length; ++i) {
        int idx = i * stride;
        float candidate = input[idx] + alpha * delta[i];
        float next = momentum * buffer[idx] + (1.0f - momentum) * candidate;

        if (clamp > 0.0f) {
            if (next > clamp) {
                next = clamp;
            } else if (next < -clamp) {
                next = -clamp;
            }
        }

        buffer[idx] = next;
        energy += (double)next * (double)next;
    }

    return energy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double update_strided_buffer(const float *input, const float *delta, float *buffer, int length, int stride, float alpha, float momentum, float clamp)
{
    if (length <= 0 || stride <= 0) {
        return 0.0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    float one_minus_momentum = 1.0f - momentum;

    size_t len = (size_t)length;
    size_t stride_sz = (size_t)stride;

    size_t vlmax = __riscv_vsetvl_e32m1(len);
    vfloat32m1_t venergy = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    if (clamp > 0.0f) {
        float neg_clamp = -clamp;
        for (size_t i = 0; i < len;) {
            size_t vl = __riscv_vsetvl_e32m1(len - i);
            size_t idx = i * stride_sz;

            const float *in_ptr = input + idx;
            float *buf_ptr = buffer + idx;

            vfloat32m1_t vin = __riscv_vlse32_v_f32m1(in_ptr, byte_stride, vl);
            vfloat32m1_t vbuf = __riscv_vlse32_v_f32m1(buf_ptr, byte_stride, vl);
            vfloat32m1_t vdel = __riscv_vle32_v_f32m1(delta + i, vl);

            vfloat32m1_t vcand = __riscv_vfmul_vf_f32m1(vdel, alpha, vl);
            vcand = __riscv_vfadd_vv_f32m1(vin, vcand, vl);

            vfloat32m1_t vnext = __riscv_vfmul_vf_f32m1(vbuf, momentum, vl);
            vfloat32m1_t vtmp = __riscv_vfmul_vf_f32m1(vcand, one_minus_momentum, vl);
            vnext = __riscv_vfadd_vv_f32m1(vnext, vtmp, vl);

            vnext = __riscv_vfmin_vf_f32m1(vnext, clamp, vl);
            vnext = __riscv_vfmax_vf_f32m1(vnext, neg_clamp, vl);

            __riscv_vsse32_v_f32m1(buf_ptr, byte_stride, vnext, vl);

            vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vnext, vnext, vl);
            venergy = __riscv_vfadd_vv_f32m1(venergy, vsq, vl);

            i += vl;
        }
    } else {
        for (size_t i = 0; i < len;) {
            size_t vl = __riscv_vsetvl_e32m1(len - i);
            size_t idx = i * stride_sz;

            const float *in_ptr = input + idx;
            float *buf_ptr = buffer + idx;

            vfloat32m1_t vin = __riscv_vlse32_v_f32m1(in_ptr, byte_stride, vl);
            vfloat32m1_t vbuf = __riscv_vlse32_v_f32m1(buf_ptr, byte_stride, vl);
            vfloat32m1_t vdel = __riscv_vle32_v_f32m1(delta + i, vl);

            vfloat32m1_t vcand = __riscv_vfmul_vf_f32m1(vdel, alpha, vl);
            vcand = __riscv_vfadd_vv_f32m1(vin, vcand, vl);

            vfloat32m1_t vnext = __riscv_vfmul_vf_f32m1(vbuf, momentum, vl);
            vfloat32m1_t vtmp = __riscv_vfmul_vf_f32m1(vcand, one_minus_momentum, vl);
            vnext = __riscv_vfadd_vv_f32m1(vnext, vtmp, vl);

            __riscv_vsse32_v_f32m1(buf_ptr, byte_stride, vnext, vl);

            vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vnext, vnext, vl);
            venergy = __riscv_vfadd_vv_f32m1(venergy, vsq, vl);

            i += vl;
        }
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(venergy, vzero, vlmax);
    float sumf = __riscv_vfmv_f_s_f32m1_f32(vsum);
    return (double)sumf;
}
