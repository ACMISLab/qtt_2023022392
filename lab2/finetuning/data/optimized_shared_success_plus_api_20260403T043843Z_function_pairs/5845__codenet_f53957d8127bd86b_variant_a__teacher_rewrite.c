/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5845
 * Dataset record id: teacher::codenet_f53957d8127bd86b_variant_a::grounded_direct_v1
 * sample_id: codenet_f53957d8127bd86b_variant_a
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
float accumulate_clipped_stride(const float *src, float *dst, int n, int stride, float decay, float clip)
{
    float sum = 0.0f;

    if (n <= 0) {
        return 0.0f;
    }
    if (stride < 1) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        int pos = i * stride;
        float mixed = dst[i] * decay + src[pos] * (1.0f - decay);

        if (mixed > clip) {
            mixed = clip;
        } else if (mixed < -clip) {
            mixed = -clip;
        }

        dst[i] = mixed;
        sum += mixed;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float accumulate_clipped_stride(const float *src, float *dst, int n, int stride, float decay, float clip)
{
    float sum = 0.0f;

    if (n <= 0) {
        return 0.0f;
    }
    if (stride < 1) {
        stride = 1;
    }

    if (!(clip > 0.0f)) {
        for (int i = 0; i < n; ++i) {
            int pos = i * stride;
            float mixed = dst[i] * decay + src[pos] * (1.0f - decay);

            if (mixed > clip) {
                mixed = clip;
            } else if (mixed < -clip) {
                mixed = -clip;
            }

            dst[i] = mixed;
            sum += mixed;
        }
        return sum;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    float one_minus_decay = 1.0f - decay;
    float neg_clip = -clip;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vdst = __riscv_vle32_v_f32m1(dst + i, vl);
        vfloat32m1_t vsrc =
            __riscv_vlse32_v_f32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vfloat32m1_t mixed = __riscv_vfadd_vv_f32m1(__riscv_vfmul_vf_f32m1(vdst, decay, vl),
                                                    __riscv_vfmul_vf_f32m1(vsrc, one_minus_decay, vl),
                                                    vl);

        mixed = __riscv_vfmin_vf_f32m1(mixed, clip, vl);
        mixed = __riscv_vfmax_vf_f32m1(mixed, neg_clip, vl);

        __riscv_vse32_v_f32m1(dst + i, mixed, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, mixed, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    sum = __riscv_vfmv_f_s_f32m1_f32(vred);

    return sum;
}
