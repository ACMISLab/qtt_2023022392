/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3796
 * Dataset record id: teacher::codenet_91c37c6db96b9adc_variant_a::grounded_direct_v1
 * sample_id: codenet_91c37c6db96b9adc_variant_a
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
float reduce_indexed_windows(const float *src, const int *index, int len, int stride, int window, float *dst) {
    if (src == 0 || index == 0 || dst == 0 || len <= 0 || stride <= 0 || window <= 0) {
        return 0.0f;
    }

    for (int j = 0; j < window; ++j) {
        dst[j] = 0.0f;
    }

    for (int i = 0; i < len; ++i) {
        int base = index[i] * stride;
        float inv = 1.0f / (1.0f + (float)i);

        for (int j = 0; j < window; ++j) {
            float v = src[base + j] * inv;
            if (v >= dst[j]) {
                dst[j] += (v - dst[j]) * 0.55f;
            } else {
                dst[j] -= (dst[j] - v) * 0.15f;
            }
        }
    }

    float total = 0.0f;
    for (int j = 0; j < window; ++j) {
        total += dst[j];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float reduce_indexed_windows(const float *src, const int *index, int len, int stride, int window, float *dst)
{
    if (src == 0 || index == 0 || dst == 0 || len <= 0 || stride <= 0 || window <= 0) {
        return 0.0f;
    }

    for (int j = 0; j < window; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(window - j));
        __riscv_vse32_v_f32m1(dst + j, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl);
        j += (int)vl;
    }

    for (int i = 0; i < len; ++i) {
        int base = index[i] * stride;
        float inv = 1.0f / (1.0f + (float)i);

        for (int j = 0; j < window; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window - j));

            vfloat32m1_t vdst = __riscv_vle32_v_f32m1(dst + j, vl);
            vfloat32m1_t vsrc = __riscv_vle32_v_f32m1(src + base + j, vl);
            vfloat32m1_t vscaled = __riscv_vfmul_vf_f32m1(vsrc, inv, vl);

            vbool32_t m_ge = __riscv_vmfge_vv_f32m1_b32(vscaled, vdst, vl);

            vfloat32m1_t vdiff_hi = __riscv_vfsub_vv_f32m1(vscaled, vdst, vl);
            vfloat32m1_t vtrue = __riscv_vfmul_vf_f32m1(vdiff_hi, 0.55f, vl);
            vtrue = __riscv_vfadd_vv_f32m1(vdst, vtrue, vl);

            vfloat32m1_t vdiff_lo = __riscv_vfsub_vv_f32m1(vdst, vscaled, vl);
            vfloat32m1_t vfalse = __riscv_vfmul_vf_f32m1(vdiff_lo, 0.15f, vl);
            vfalse = __riscv_vfsub_vv_f32m1(vdst, vfalse, vl);

            vfloat32m1_t vnew = __riscv_vmerge_vvm_f32m1(vfalse, vtrue, m_ge, vl);
            __riscv_vse32_v_f32m1(dst + j, vnew, vl);

            j += (int)vl;
        }
    }

    float total = 0.0f;
    for (int j = 0; j < window; ++j) {
        total += dst[j];
    }

    return total;
}
