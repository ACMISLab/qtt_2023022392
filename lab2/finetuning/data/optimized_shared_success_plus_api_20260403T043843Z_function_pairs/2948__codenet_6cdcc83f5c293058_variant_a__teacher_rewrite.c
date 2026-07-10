/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2948
 * Dataset record id: teacher::codenet_6cdcc83f5c293058_variant_a::grounded_direct_v1
 * sample_id: codenet_6cdcc83f5c293058_variant_a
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
int parse_scatter_reduce(const char *str, int *bins, int bin_count, int stride, int max_items)
{
    int i = 0;
    int item = 0;
    int running_sum = 0;

    if (str == 0 || bins == 0 || bin_count <= 0 || max_items <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (str[i] != '\0' && item < max_items) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        while (((str[i] >= 9 && str[i] <= 13) || str[i] == 32) && str[i] != '\0') {
            i++;
        }

        if (str[i] == '-') {
            sign = -1;
            i++;
        } else if (str[i] == '+') {
            i++;
        }

        while (str[i] >= '0' && str[i] <= '9') {
            value = value * 10 + (str[i] - '0');
            has_digit = 1;
            i++;
        }

        if (has_digit) {
            int idx = (item * stride) % bin_count;
            int updated = bins[idx] + sign * value;

            if (updated > 1000000) {
                updated = 1000000;
            } else if (updated < -1000000) {
                updated = -1000000;
            }

            bins[idx] = updated;
            running_sum += updated;
            item++;
        } else if (str[i] != '\0') {
            i++;
        }
    }

    for (int j = stride; j < bin_count; j += stride) {
        if (bins[j] > bins[0]) {
            bins[0] = bins[j];
        }
    }

    return running_sum + bins[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_scatter_reduce(const char *str, int *bins, int bin_count, int stride, int max_items)
{
    int i = 0;
    int item = 0;
    int running_sum = 0;

    if (str == 0 || bins == 0 || bin_count <= 0 || max_items <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (str[i] != '\0' && item < max_items) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        while (((str[i] >= 9 && str[i] <= 13) || str[i] == 32) && str[i] != '\0') {
            i++;
        }

        if (str[i] == '-') {
            sign = -1;
            i++;
        } else if (str[i] == '+') {
            i++;
        }

        while (str[i] >= '0' && str[i] <= '9') {
            value = value * 10 + (str[i] - '0');
            has_digit = 1;
            i++;
        }

        if (has_digit) {
            int idx = (item * stride) % bin_count;
            int updated = bins[idx] + sign * value;

            if (updated > 1000000) {
                updated = 1000000;
            } else if (updated < -1000000) {
                updated = -1000000;
            }

            bins[idx] = updated;
            running_sum += updated;
            item++;
        } else if (str[i] != '\0') {
            i++;
        }
    }

    if (stride < bin_count) {
        int current_max = bins[0];
        int count = (bin_count - 1) / stride;
        int processed = 0;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vmax = __riscv_vmv_v_x_i32m1(current_max, vlmax);

        while (processed < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
            const int *base = bins + (processed + 1) * stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
            vmax = __riscv_vmax_vv_i32m1_tu(vmax, vmax, v, vl);

            processed += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(current_max, vlmax);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax, vinit, vlmax);
        bins[0] = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return running_sum + bins[0];
}
