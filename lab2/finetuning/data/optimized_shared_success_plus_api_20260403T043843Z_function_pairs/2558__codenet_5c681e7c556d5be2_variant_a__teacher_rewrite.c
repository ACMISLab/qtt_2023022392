/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2558
 * Dataset record id: teacher::codenet_5c681e7c556d5be2_variant_a::grounded_direct_v1
 * sample_id: codenet_5c681e7c556d5be2_variant_a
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
int pull_minima_forward(int *data, int length, int passes, long long *prefix_sum) {
    if (data == 0 || length <= 0 || passes <= 0) {
        if (prefix_sum != 0) {
            *prefix_sum = 0;
        }
        return 0;
    }

    if (passes > length) {
        passes = length;
    }

    int sorted_end = 0;
    long long sum = 0;

    while (sorted_end < passes) {
        int min_pos = sorted_end;
        int current = sorted_end + 1;

        while (current < length) {
            if (data[current] < data[min_pos]) {
                min_pos = current;
            }
            current++;
        }

        if (min_pos != sorted_end) {
            int min_value = data[min_pos];
            int shift = min_pos;
            while (shift > sorted_end) {
                data[shift] = data[shift - 1];
                shift--;
            }
            data[sorted_end] = min_value;
        }

        sum += (long long)data[sorted_end];
        sorted_end++;
    }

    if (prefix_sum != 0) {
        *prefix_sum = sum;
    }

    return passes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pull_minima_forward(int *data, int length, int passes, long long *prefix_sum)
{
    if (data == 0 || length <= 0 || passes <= 0) {
        if (prefix_sum != 0) {
            *prefix_sum = 0;
        }
        return 0;
    }

    if (passes > length) {
        passes = length;
    }

    int sorted_end = 0;
    long long sum = 0;

    while (sorted_end < passes) {
        int min_pos = sorted_end;
        int current = sorted_end + 1;

        while (current < length) {
            if (data[current] < data[min_pos]) {
                min_pos = current;
            }
            current++;
        }

        if (min_pos != sorted_end) {
            int min_value = data[min_pos];
            int remaining = min_pos - sorted_end;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)remaining);
                int read_start = sorted_end + (remaining - (int)vl);
                vint32m2_t v = __riscv_vle32_v_i32m2((const int32_t *)(data + read_start), vl);
                __riscv_vse32_v_i32m2((int32_t *)(data + read_start + 1), v, vl);
                remaining -= (int)vl;
            }

            data[sorted_end] = min_value;
        }

        sum += (long long)data[sorted_end];
        sorted_end++;
    }

    if (prefix_sum != 0) {
        *prefix_sum = sum;
    }

    return passes;
}
