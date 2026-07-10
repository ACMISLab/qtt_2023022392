/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2764
 * Dataset record id: teacher::codenet_661e3064092b4839_variant_a::grounded_direct_v1
 * sample_id: codenet_661e3064092b4839_variant_a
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
int recompute_strided_positive_mean(const float *samples, int size, int stride, float offset, float *mean, int *labels)
{
    float acc = 0.0f;
    int count = 0;
    int i;

    for (i = 0; i < size; ++i) {
        int idx = i * stride;
        float value = samples[idx] - offset;
        if (value > 0.0f) {
            acc += value;
            labels[idx] = 1;
            count++;
        } else {
            labels[idx] = 0;
        }
    }

    if (count > 0) {
        *mean = acc / (float)count;
    } else {
        *mean = 0.0f;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int recompute_strided_positive_mean(const float *samples, int size, int stride, float offset, float *mean, int *labels)
{
    if (size <= 0) {
        *mean = 0.0f;
        return 0;
    }

    ptrdiff_t sample_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    ptrdiff_t label_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)size);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    const vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    const vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vone_i = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int i = 0; i < size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(size - i));

        const float *sample_ptr = samples + (ptrdiff_t)i * (ptrdiff_t)stride;
        vfloat32m1_t v_samples = __riscv_vlse32_v_f32m1(sample_ptr, sample_byte_stride, vl);
        vfloat32m1_t v_shifted = __riscv_vfsub_vf_f32m1(v_samples, offset, vl);

        vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(v_shifted, 0.0f, vl);
        vint32m1_t vlabels = __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mpos, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(labels + (ptrdiff_t)i * (ptrdiff_t)stride), label_byte_stride, vlabels, vl);

        vfloat32m1_t vpos = __riscv_vfmax_vf_f32m1(v_shifted, 0.0f, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vpos, vl);
        vcnt = __riscv_vadd_vv_i32m1(vcnt, vlabels, vl);

        i += (int)vl;
    }

    vfloat32m1_t v_sumred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero_f, vlmax);
    float acc = __riscv_vfmv_f_s_f32m1_f32(v_sumred);

    vint32m1_t v_cntred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero_i, vlmax);
    int count = __riscv_vmv_x_s_i32m1_i32(v_cntred);

    if (count > 0) {
        *mean = acc / (float)count;
    } else {
        *mean = 0.0f;
    }

    return count;
}
