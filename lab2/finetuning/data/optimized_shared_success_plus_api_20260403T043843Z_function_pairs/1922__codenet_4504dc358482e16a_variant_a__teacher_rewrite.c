/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1922
 * Dataset record id: teacher::codenet_4504dc358482e16a_variant_a::grounded_direct_v1
 * sample_id: codenet_4504dc358482e16a_variant_a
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
float reduce_strided_conditional(const float *input, int length, int stride, float threshold, float *scratch)
{
    if (input == 0 || scratch == 0 || length <= 0 || stride <= 0) {
        return 0.0f;
    }

    int count = 0;
    for (int i = 0; i < length; i += stride) {
        float v = *(input + i);
        if (v > threshold) {
            scratch[count++] = v - threshold;
        } else {
            scratch[count++] = 0.5f * v;
        }
    }

    while (count > 1) {
        int write = 0;
        for (int i = 0; i + 1 < count; i += 2) {
            float merged = scratch[i] + scratch[i + 1];
            if (merged < 0.0f) {
                merged = 0.0f;
            }
            scratch[write++] = merged;
        }
        if (count & 1) {
            scratch[write++] = scratch[count - 1];
        }
        count = write;
    }

    return scratch[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float reduce_strided_conditional(const float *input, int length, int stride, float threshold, float *scratch)
{
    if (input == 0 || scratch == 0 || length <= 0 || stride <= 0) {
        return 0.0f;
    }

    int count = (length + stride - 1) / stride;
    ptrdiff_t in_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const float *base = input + (ptrdiff_t)k * (ptrdiff_t)stride;

        vfloat32m1_t vin = __riscv_vlse32_v_f32m1(base, in_byte_stride, vl);
        vbool32_t mgt = __riscv_vmfgt_vf_f32m1_b32(vin, threshold, vl);
        vfloat32m1_t vsub = __riscv_vfsub_vf_f32m1(vin, threshold, vl);
        vfloat32m1_t vhalf = __riscv_vfmul_vf_f32m1(vin, 0.5f, vl);
        vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vhalf, vsub, mgt, vl);

        __riscv_vse32_v_f32m1(scratch + k, vout, vl);
        k += (int)vl;
    }

    while (count > 1) {
        int pairs = count >> 1;
        int write = 0;
        int i = 0;
        ptrdiff_t pair_stride = (ptrdiff_t)(2 * (int)sizeof(float));

        while (write < pairs) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pairs - write));
            vfloat32m1_t va = __riscv_vlse32_v_f32m1(scratch + i, pair_stride, vl);
            vfloat32m1_t vb = __riscv_vlse32_v_f32m1(scratch + i + 1, pair_stride, vl);
            vfloat32m1_t vs = __riscv_vfadd_vv_f32m1(va, vb, vl);
            vfloat32m1_t vclamp = __riscv_vfmax_vf_f32m1(vs, 0.0f, vl);

            __riscv_vse32_v_f32m1(scratch + write, vclamp, vl);

            write += (int)vl;
            i += (int)(2 * (int)vl);
        }

        if (count & 1) {
            scratch[write++] = scratch[count - 1];
        }
        count = write;
    }

    return scratch[0];
}
