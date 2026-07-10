/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1011
 * Dataset record id: teacher::codenet_2391ab999a431a34_variant_a::grounded_direct_v1
 * sample_id: codenet_2391ab999a431a34_variant_a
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
int reverse_stride_deficit_histogram(const int *a, int n, int start, int left, int stride,
                                     int pivot, int *bins, int bin_count, long long *total_deficit)
{
    if (!a || !bins || !total_deficit || n <= 0 || bin_count <= 0 || stride <= 0) {
        return -1;
    }

    if (start >= n) {
        start = n - 1;
    }
    if (start < 0) {
        return -1;
    }
    if (left < 0) {
        left = 0;
    }

    for (int i = 0; i < bin_count; ++i) {
        bins[i] = 0;
    }

    if (left > start) {
        *total_deficit = 0;
        return -1;
    }

    long long deficit_sum = 0;
    int max_deficit = 0;
    int max_deficit_idx = -1;

    for (int k = start; k >= left; k -= stride) {
        int v = *(a + k);
        int bucket = (k - left) % bin_count;

        if (v < pivot) {
            int deficit = pivot - v;
            bins[bucket] += deficit;
            deficit_sum += deficit;

            if (deficit > max_deficit) {
                max_deficit = deficit;
                max_deficit_idx = k;
            }
        } else {
            int excess = v - pivot;
            if (excess >= bins[bucket]) {
                bins[bucket] = 0;
            } else {
                bins[bucket] -= excess;
            }
        }
    }

    *total_deficit = deficit_sum;
    return max_deficit_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_deficit_histogram(const int *a, int n, int start, int left, int stride, int pivot, int *bins, int bin_count, long long *total_deficit)
{
    if (!a || !bins || !total_deficit || n <= 0 || bin_count <= 0 || stride <= 0) {
        return -1;
    }

    if (start >= n) {
        start = n - 1;
    }
    if (start < 0) {
        return -1;
    }
    if (left < 0) {
        left = 0;
    }

    for (int i = 0; i < bin_count; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(bin_count - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(bins + i), vz, vl);
        i += (int)vl;
    }

    if (left > start) {
        *total_deficit = 0;
        return -1;
    }

    long long deficit_sum = 0;
    int max_deficit = 0;
    int max_deficit_idx = -1;

    for (int k = start; k >= left; k -= stride) {
        int v = a[k];
        int bucket = (k - left) % bin_count;

        if (v < pivot) {
            int deficit = pivot - v;
            bins[bucket] += deficit;
            deficit_sum += (long long)deficit;

            if (deficit > max_deficit) {
                max_deficit = deficit;
                max_deficit_idx = k;
            }
        } else {
            int excess = v - pivot;
            int cur = bins[bucket];
            bins[bucket] = (excess >= cur) ? 0 : (cur - excess);
        }
    }

    *total_deficit = deficit_sum;
    return max_deficit_idx;
}
