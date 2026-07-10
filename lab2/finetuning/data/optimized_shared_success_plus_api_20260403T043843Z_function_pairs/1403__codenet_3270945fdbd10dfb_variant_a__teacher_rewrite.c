/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1403
 * Dataset record id: teacher::codenet_3270945fdbd10dfb_variant_a::grounded_direct_v1
 * sample_id: codenet_3270945fdbd10dfb_variant_a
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
float update_stride_and_reduce(const float *src, float *dst, int n, int stride, float bias)
{
    if (n <= 0 || stride <= 0) {
        return 0.0f;
    }

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        float v = src[idx] + (float)(i + 1) + bias;

        if (v > 0.0f) {
            dst[idx] = v;
        } else {
            dst[idx] = 0.5f * v;
        }

        sum += dst[idx];
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float update_stride_and_reduce(const float *src, float *dst, int n, int stride, float bias)
{
    if (n <= 0 || stride <= 0) {
        return 0.0f;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    float tail_sum = 0.0f;

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        const float *sptr = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        float *dptr = dst + (ptrdiff_t)i * (ptrdiff_t)stride;

        vfloat32m1_t vsrc = __riscv_vlse32_v_f32m1(sptr, byte_stride, vl);

        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (unsigned int)(i + 1), vl);
        vfloat32m1_t vinc = __riscv_vfcvt_f_xu_v_f32m1(vindex, vl);
        vinc = __riscv_vfadd_vf_f32m1(vinc, bias, vl);

        vfloat32m1_t v = __riscv_vfadd_vv_f32m1(vsrc, vinc, vl);
        vfloat32m1_t vhalf = __riscv_vfmul_vf_f32m1(v, 0.5f, vl);
        vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(v, 0.0f, vl);
        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vhalf, v, mpos, vl);

        __riscv_vsse32_v_f32m1(dptr, byte_stride, vout, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vout, vl);
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vsum, vzero, vl);
    float sum = __riscv_vfmv_f_s_f32m1_f32(vred);

    for (; i < n; ++i) {
        int idx = i * stride;
        float v = src[idx] + (float)(i + 1) + bias;
        float out = (v > 0.0f) ? v : (0.5f * v);
        dst[idx] = out;
        tail_sum += out;
    }

    return sum + tail_sum;
}
