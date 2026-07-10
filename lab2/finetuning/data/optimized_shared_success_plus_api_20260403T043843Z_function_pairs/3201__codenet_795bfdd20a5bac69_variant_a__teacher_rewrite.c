/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3201
 * Dataset record id: teacher::codenet_795bfdd20a5bac69_variant_a::grounded_direct_v1
 * sample_id: codenet_795bfdd20a5bac69_variant_a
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
int upsert_strided_pair(int *buffer, int length, int capacity, int stride, int key, int delta)
{
    if (buffer == 0 || stride < 2 || length < 0 || capacity < 0 || length > capacity) {
        return -1;
    }

    int left = 0;
    int right = length - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        int mid_key = buffer[mid * stride];

        if (mid_key > key) {
            right = mid - 1;
        } else if (mid_key < key) {
            left = mid + 1;
        } else {
            buffer[mid * stride + 1] += delta;
            return length;
        }
    }

    if (length >= capacity) {
        return -1;
    }

    int insert_pos = left;
    int i = length;
    while (i > insert_pos) {
        int dst = i * stride;
        int src = (i - 1) * stride;
        int j = 0;
        while (j < stride) {
            buffer[dst + j] = buffer[src + j];
            ++j;
        }
        --i;
    }

    int base = insert_pos * stride;
    buffer[base] = key;
    buffer[base + 1] = delta;

    int j = 2;
    while (j < stride) {
        buffer[base + j] = 0;
        ++j;
    }

    return length + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int upsert_strided_pair(int *buffer, int length, int capacity, int stride, int key, int delta)
{
    if (buffer == 0 || stride < 2 || length < 0 || capacity < 0 || length > capacity) {
        return -1;
    }

    int left = 0;
    int right = length - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        int mid_key = buffer[mid * stride];

        if (mid_key > key) {
            right = mid - 1;
        } else if (mid_key < key) {
            left = mid + 1;
        } else {
            buffer[mid * stride + 1] += delta;
            return length;
        }
    }

    if (length >= capacity) {
        return -1;
    }

    int insert_pos = left;
    if (insert_pos < length) {
        int *src = buffer + insert_pos * stride;
        int *dst = src + stride;
        size_t count = (size_t)(length - insert_pos) * (size_t)stride;
        while (count) {
            size_t vl = __riscv_vsetvl_e32m8(count);
            count -= vl;
            vint32m8_t v = __riscv_vle32_v_i32m8(src + count, vl);
            __riscv_vse32_v_i32m8(dst + count, v, vl);
        }
    }

    int base = insert_pos * stride;
    buffer[base] = key;
    buffer[base + 1] = delta;

    int rem = stride - 2;
    if (rem > 0) {
        int *p = buffer + base + 2;
        size_t n = (size_t)rem;
        while (n) {
            size_t vl = __riscv_vsetvl_e32m8(n);
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(p, vz, vl);
            p += vl;
            n -= vl;
        }
    }

    return length + 1;
}
