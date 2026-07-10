/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0348
 * Dataset record id: teacher::codenet_0486de5ef6bd068f_variant_a::grounded_direct_v1
 * sample_id: codenet_0486de5ef6bd068f_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
unsigned int flip_numbers_with_stride(unsigned int *arr, int length, int totalBits, int stride)
{
    unsigned int flipNumber = 1u;
    unsigned int changed = 0u;
    int i;
    int idx;
    int limit;

    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0u;
    }

    limit = totalBits;
    if (limit < 1) {
        limit = 1;
    }
    if (limit > (int)(8 * sizeof(unsigned int))) {
        limit = (int)(8 * sizeof(unsigned int));
    }

    for (i = 1; i < limit; i++) {
        flipNumber += (1u << i);
    }

    for (idx = 0; idx < length; idx += stride) {
        unsigned int oldValue = arr[idx];
        unsigned int newValue = oldValue ^ flipNumber;
        if (newValue != oldValue) {
            arr[idx] = newValue;
            changed += 1u;
        }
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int flip_numbers_with_stride(unsigned int *arr, int length, int totalBits, int stride)
{
    unsigned int flipNumber = 1u;
    int i;
    int limit;

    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0u;
    }

    limit = totalBits;
    if (limit < 1) {
        limit = 1;
    }
    if (limit > (int)(8 * sizeof(unsigned int))) {
        limit = (int)(8 * sizeof(unsigned int));
    }

    for (i = 1; i < limit; i++) {
        flipNumber += (1u << i);
    }

    {
        int count = ((length - 1) / stride) + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);
        uint32_t *base = (uint32_t *)(void *)arr;

        for (i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vuint32m1_t vs = __riscv_vlse32_v_u32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
            vuint32m1_t vx = __riscv_vxor_vx_u32m1(vs, (uint32_t)flipNumber, vl);
            __riscv_vsse32_v_u32m1(base + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vx, vl);
            i += (int)vl;
        }

        return (unsigned int)count;
    }
}
