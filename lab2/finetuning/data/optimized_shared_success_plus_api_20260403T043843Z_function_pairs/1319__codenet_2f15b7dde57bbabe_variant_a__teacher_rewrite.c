/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1319
 * Dataset record id: teacher::codenet_2f15b7dde57bbabe_variant_a::grounded_direct_v1
 * sample_id: codenet_2f15b7dde57bbabe_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int summarize_strided_values(const int *src, int length, int stride,
                             int *uniq_values, int *uniq_counts, int max_uniq,
                             long long *positive_sum) {
    int i = 0;
    int used = 0;
    long long sum = 0;

    if (!src || !uniq_values || !uniq_counts || length < 0 || stride <= 0 || max_uniq < 0) {
        return -1;
    }

    while (i < max_uniq) {
        uniq_values[i] = 0;
        uniq_counts[i] = 0;
        i++;
    }

    i = 0;
    while (i < length) {
        int v = src[i * stride];
        int j = 0;
        int found = 0;

        if (v > 0) {
            sum += (long long)v;
        }

        while (j < used) {
            if (uniq_values[j] == v) {
                uniq_counts[j] += 1;
                found = 1;
                break;
            }
            j++;
        }

        if (!found && used < max_uniq) {
            uniq_values[used] = v;
            uniq_counts[used] = 1;
            used++;
        }

        i++;
    }

    if (positive_sum) {
        *positive_sum = sum;
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_values(const int *src, int length, int stride,
                             int *uniq_values, int *uniq_counts, int max_uniq,
                             long long *positive_sum)
{
    if (!src || !uniq_values || !uniq_counts || length < 0 || stride <= 0 || max_uniq < 0) {
        return -1;
    }

    {
        size_t i = 0;
        size_t n = (size_t)max_uniq;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - i);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(uniq_values + i, z, vl);
            __riscv_vse32_v_i32m1(uniq_counts + i, z, vl);
            i += vl;
        }
    }

    int used = 0;
    long long sum = 0;

    for (int i = 0; i < length; ++i) {
        int v = src[i * stride];

        if (v > 0) {
            sum += (long long)v;
        }

        int found = 0;
        for (int j = 0; j < used; ++j) {
            if (uniq_values[j] == v) {
                uniq_counts[j] += 1;
                found = 1;
                break;
            }
        }

        if (!found && used < max_uniq) {
            uniq_values[used] = v;
            uniq_counts[used] = 1;
            used++;
        }
    }

    if (positive_sum) {
        *positive_sum = sum;
    }

    return used;
}
