/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5171
 * Dataset record id: teacher::codenet_cca0969e6d540e55_variant_a::grounded_direct_v1
 * sample_id: codenet_cca0969e6d540e55_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
unsigned long long summarize_strided_digits(const unsigned int *input, int length, int stride, unsigned int base, unsigned int threshold, unsigned int *picked, int picked_cap) {
    if (input == 0 || picked == 0 || length <= 0 || stride <= 0 || picked_cap <= 0 || base < 2u) {
        return 0ull;
    }

    int i = 0;
    int out_len = 0;
    unsigned long long total = 0ull;

    while (i < length) {
        unsigned int value = *(input + i);
        unsigned int local = 0u;

        do {
            unsigned int digit = value % base;
            local += digit;

            if (digit >= threshold && out_len < picked_cap) {
                picked[out_len] = digit + (unsigned int)(i % stride + 1);
                out_len++;
            }

            value /= base;
        } while (value != 0u);

        total += (unsigned long long)local * (unsigned long long)(i + 1);
        i += stride;
    }

    int left = 0;
    int right = out_len - 1;
    while (left < right) {
        unsigned int tmp = picked[left];
        picked[left] = picked[right];
        picked[right] = tmp;
        left++;
        right--;
    }

    return total + (unsigned long long)out_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long summarize_strided_digits(const unsigned int *input, int length, int stride, unsigned int base, unsigned int threshold, unsigned int *picked, int picked_cap)
{
    if (input == 0 || picked == 0 || length <= 0 || stride <= 0 || picked_cap <= 0 || base < 2u) {
        return 0ull;
    }

    int out_len = 0;
    unsigned long long total = 0ull;

    for (int i = 0; i < length; i += stride) {
        unsigned int value = input[i];
        unsigned int local = 0u;

        do {
            unsigned int digit = value % base;
            local += digit;

            if (digit >= threshold && out_len < picked_cap) {
                picked[out_len++] = digit + 1u;
            }

            value /= base;
        } while (value != 0u);

        total += (unsigned long long)local * (unsigned long long)(i + 1);
    }

    int left = 0;
    int right = out_len;
    while (right - left > 1) {
        size_t pairs = (size_t)(right - left) / 2u;
        if (pairs == 0) {
            break;
        }
        size_t vl = __riscv_vsetvl_e32m1(pairs);

        vuint32m1_t v_front = __riscv_vle32_v_u32m1((const uint32_t *)(picked + left), vl);
        vuint32m1_t v_back = __riscv_vle32_v_u32m1((const uint32_t *)(picked + (right - (int)vl)), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t ridx = __riscv_vrsub_vx_u32m1(vid, (uint32_t)(vl - 1u), vl);
        v_front = __riscv_vrgather_vv_u32m1(v_front, ridx, vl);
        v_back = __riscv_vrgather_vv_u32m1(v_back, ridx, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(picked + left), v_back, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(picked + (right - (int)vl)), v_front, vl);

        left += (int)vl;
        right -= (int)vl;
    }

    return total + (unsigned long long)out_len;
}
