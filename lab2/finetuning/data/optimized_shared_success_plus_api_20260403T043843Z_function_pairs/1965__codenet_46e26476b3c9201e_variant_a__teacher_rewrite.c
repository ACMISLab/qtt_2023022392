/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1965
 * Dataset record id: teacher::codenet_46e26476b3c9201e_variant_a::grounded_direct_v1
 * sample_id: codenet_46e26476b3c9201e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int strided_prefix_trigger(int *data, int size, int stride, int bias, int threshold) {
    if (data == 0 || size <= 0 || stride <= 0) {
        return -1;
    }

    int running = 0;
    int trigger_index = -1;

    for (int i = 0; i < size; i += stride) {
        int *cell = data + i;
        int v = *cell + bias;

        if (i >= stride) {
            int prev = *(data + i - stride);
            if (v < prev) {
                v += (prev - v) / 2;
            }
        }

        if (v < 0) {
            v = 0;
        }

        *cell = v;
        running += v;

        if (trigger_index < 0 && running >= threshold) {
            trigger_index = i;
        }
    }

    return trigger_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_prefix_trigger(int *data, int size, int stride, int bias, int threshold)
{
    if (data == 0 || size <= 0 || stride <= 0) {
        return -1;
    }

    int count = size / stride;
    if (size % stride != 0) {
        count += 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    int processed = 0;
    while (processed < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
        int32_t *base = (int32_t *)(data + processed * stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        v = __riscv_vadd_vx_i32m1(v, (int32_t)bias, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);
        processed += (int)vl;
    }

    int running = 0;
    int trigger_index = -1;

    for (int logical = 0; logical < count; ++logical) {
        int i = logical * stride;

        int v = data[i];

        if (logical > 0) {
            int prev = data[i - stride];
            if (v < prev) {
                v += (prev - v) / 2;
            }
        }

        if (v < 0) {
            v = 0;
        }

        data[i] = v;
        running += v;

        if (trigger_index < 0 && running >= threshold) {
            trigger_index = i;
        }
    }

    return trigger_index;
}
