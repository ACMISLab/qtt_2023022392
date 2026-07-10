/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0395
 * Dataset record id: teacher::codenet_07ee0c119769aabb_variant_a::grounded_direct_v1
 * sample_id: codenet_07ee0c119769aabb_variant_a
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
float stride_threshold_reduce(const float *src, const float *bias, float *dst, int n, int stride, float threshold)
{
    float sum = 0.0f;
    int idx = 0;
    if (stride <= 0) {
        return 0.0f;
    }

    for (int i = 0; i < n; ++i) {
        float v = src[idx] + bias[i];
        if (v > threshold) {
            dst[i] = v - threshold;
        } else {
            dst[i] = 0.0f;
        }
        if (i > 0 && dst[i] < dst[i - 1]) {
            dst[i] = 0.5f * (dst[i] + dst[i - 1]);
        }
        sum += dst[i];
        idx += stride;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float stride_threshold_reduce(const float *src, const float *bias, float *dst, int n, int stride, float threshold)
{
    float sum = 0.0f;
    int idx = 0;

    if (stride <= 0) {
        return 0.0f;
    }

    long byte_stride = (long)stride * (long)sizeof(float);
    float prev = 0.0f;
    int i = 0;
    while (i < n) {
        size_t avail = (size_t)(n - i);
        size_t req = avail < 16 ? avail : 16;
        size_t vl = __riscv_vsetvl_e32m1(req);

        vfloat32m1_t vsrc = __riscv_vlse32_v_f32m1(src + idx, byte_stride, vl);
        vfloat32m1_t vbias = __riscv_vle32_v_f32m1(bias + i, vl);
        vfloat32m1_t vraw = __riscv_vfadd_vv_f32m1(vsrc, vbias, vl);
        vfloat32m1_t vbase = __riscv_vfsub_vf_f32m1(vraw, threshold, vl);
        vbase = __riscv_vfmax_vf_f32m1(vbase, 0.0f, vl);

        vfloat32m1_t out = vbase;
        for (size_t iter = 0; iter < vl; ++iter) {
            vfloat32m1_t shifted = __riscv_vfslide1up_vf_f32m1(out, prev, vl);
            vfloat32m1_t avg = __riscv_vfadd_vv_f32m1(vbase, shifted, vl);
            avg = __riscv_vfmul_vf_f32m1(avg, 0.5f, vl);
            out = __riscv_vfmax_vv_f32m1(vbase, avg, vl);
        }
        __riscv_vse32_v_f32m1(dst + i, out, vl);

        for (size_t j = 0; j < vl; ++j) {
            sum += dst[i + (int)j];
        }
        prev = dst[i + (int)vl - 1];

        i += (int)vl;
        idx += (int)vl * stride;
    }

    return sum;
}
