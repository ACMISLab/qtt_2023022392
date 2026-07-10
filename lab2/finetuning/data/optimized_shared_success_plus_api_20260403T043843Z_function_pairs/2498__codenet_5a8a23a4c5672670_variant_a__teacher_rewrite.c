/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2498
 * Dataset record id: teacher::codenet_5a8a23a4c5672670_variant_a::grounded_direct_v1
 * sample_id: codenet_5a8a23a4c5672670_variant_a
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
int max_unique_window_sum_strided(const int *data, int count, int stride, int max_value, unsigned char *mark) {
    if (data == 0 || mark == 0 || count <= 0 || stride <= 0 || max_value < 0) {
        return 0;
    }

    for (int i = 0; i <= max_value; ++i) {
        mark[i] = 0;
    }

    int left = 0;
    int window_sum = 0;
    int best_sum = 0;

    for (int right = 0; right < count; ++right) {
        int v = data[right * stride];

        if (v < 0 || v > max_value) {
            while (left < right) {
                int drop = data[left * stride];
                if (drop >= 0 && drop <= max_value && mark[drop]) {
                    mark[drop] = 0;
                    window_sum -= drop;
                }
                ++left;
            }
            left = right + 1;
            continue;
        }

        while (mark[v]) {
            int drop = data[left * stride];
            if (drop >= 0 && drop <= max_value && mark[drop]) {
                mark[drop] = 0;
                window_sum -= drop;
            }
            ++left;
        }

        mark[v] = 1;
        window_sum += v;

        if (window_sum > best_sum) {
            best_sum = window_sum;
        }
    }

    while (left < count) {
        int drop = data[left * stride];
        if (drop >= 0 && drop <= max_value) {
            mark[drop] = 0;
        }
        ++left;
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_unique_window_sum_strided(const int *data, int count, int stride, int max_value, unsigned char *mark)
{
    if (data == 0 || mark == 0 || count <= 0 || stride <= 0 || max_value < 0) {
        return 0;
    }

    {
        const size_t limit = (size_t)max_value + 1;
        size_t i = 0;
        while (i < limit) {
            size_t vl = __riscv_vsetvl_e8m8(limit - i);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
            __riscv_vse8_v_u8m8((uint8_t *)(mark + i), vz, vl);
            i += vl;
        }
    }

    int left = 0;
    int window_sum = 0;
    int best_sum = 0;
    const ptrdiff_t stride_elems = (ptrdiff_t)stride;
    const int *right_ptr = data;
    const int *left_ptr = data;

    for (int right = 0; right < count; ++right, right_ptr += stride_elems) {
        int v = *right_ptr;

        if (v < 0 || v > max_value) {
            while (left < right) {
                int drop = *left_ptr;
                if (drop >= 0 && drop <= max_value && mark[drop]) {
                    mark[drop] = 0;
                    window_sum -= drop;
                }
                ++left;
                left_ptr += stride_elems;
            }
            left = right + 1;
            left_ptr = right_ptr + stride_elems;
            continue;
        }

        while (mark[v]) {
            int drop = *left_ptr;
            if (drop >= 0 && drop <= max_value && mark[drop]) {
                mark[drop] = 0;
                window_sum -= drop;
            }
            ++left;
            left_ptr += stride_elems;
        }

        mark[v] = 1;
        window_sum += v;
        if (window_sum > best_sum) {
            best_sum = window_sum;
        }
    }

    while (left < count) {
        int drop = *left_ptr;
        if (drop >= 0 && drop <= max_value) {
            mark[drop] = 0;
        }
        ++left;
        left_ptr += stride_elems;
    }

    return best_sum;
}
