/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0566
 * Dataset record id: teacher::codenet_258ba114d34b4e97_variant_a::grounded_direct_v1
 * sample_id: codenet_258ba114d34b4e97_variant_a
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
float thresholded_stride_blend(float *dst, const float *a, const float *b, int count, int stride, float bias) {
    int i = 0;
    int idx = 0;
    float acc = 0.0f;

    if (count <= 0 || stride <= 0) {
        return 0.0f;
    }

    while (i < count) {
        float merged = a[idx] - b[idx] + bias;
        if (merged > 0.0f) {
            dst[idx] = 0.75f * dst[idx] + 0.25f * merged;
        } else {
            dst[idx] = dst[idx] + merged;
        }
        acc += dst[idx];
        idx += stride;
        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float thresholded_stride_blend(float *dst, const float *a, const float *b, int count, int stride, float bias)
{
    int i = 0;
    float acc = 0.0f;

    if (count <= 0 || stride <= 0) {
        return 0.0f;
    }

    long byte_stride = (long)stride * (long)sizeof(float);

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const float *a_base = a + (long)i * (long)stride;
        const float *b_base = b + (long)i * (long)stride;
        float *d_base = dst + (long)i * (long)stride;

        vfloat32m1_t va = __riscv_vlse32_v_f32m1(a_base, byte_stride, vl);
        vfloat32m1_t vb = __riscv_vlse32_v_f32m1(b_base, byte_stride, vl);
        vfloat32m1_t vd = __riscv_vlse32_v_f32m1(d_base, byte_stride, vl);

        vfloat32m1_t vneg_b = __riscv_vfmul_vf_f32m1(vb, -1.0f, vl);
        vfloat32m1_t vmerged = __riscv_vfadd_vv_f32m1(va, vneg_b, vl);
        vmerged = __riscv_vfadd_vf_f32m1(vmerged, bias, vl);

        vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(vmerged, 0.0f, vl);

        vfloat32m1_t vpos = __riscv_vfadd_vv_f32m1(
            __riscv_vfmul_vf_f32m1(vd, 0.75f, vl),
            __riscv_vfmul_vf_f32m1(vmerged, 0.25f, vl),
            vl);
        vfloat32m1_t vneg = __riscv_vfadd_vv_f32m1(vd, vmerged, vl);

        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vneg, vpos, mpos, vl);

        __riscv_vsse32_v_f32m1(d_base, byte_stride, vout, vl);

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vout, vzero, vl);
        acc += __riscv_vfmv_f_s_f32m1_f32(vsum);
        i += (int)vl;
    }

    return acc;
}
