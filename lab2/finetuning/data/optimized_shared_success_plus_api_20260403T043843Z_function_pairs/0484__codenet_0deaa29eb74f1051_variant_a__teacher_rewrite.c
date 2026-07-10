/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0484
 * Dataset record id: teacher::codenet_0deaa29eb74f1051_variant_a::grounded_direct_v1
 * sample_id: codenet_0deaa29eb74f1051_variant_a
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
int merge_stride_filter_reduce(const int *nums1, int nums1Size,
                               const int *nums2, int nums2Size,
                               int *out, int outCapacity,
                               int stride, int threshold, int *reduction_sum)
{
    int index1 = 0;
    int index2 = 0;
    int out_index = 0;
    int sum = 0;

    if (stride < 1) {
        stride = 1;
    }

    while (index1 < nums1Size && index2 < nums2Size && out_index < outCapacity) {
        int v1 = nums1[index1];
        int v2 = nums2[index2];
        int chosen;

        if (((index1 + index2) & 1) == 0) {
            chosen = (v1 <= v2) ? v1 : v2;
        } else {
            chosen = (v1 >= v2) ? v1 : v2;
        }

        if (chosen >= threshold || (out_index % stride) == 0) {
            out[out_index++] = chosen;
            sum += chosen;
        }

        if (chosen == v1) {
            index1 += stride;
        } else {
            index2 += stride;
        }
    }

    while (index1 < nums1Size && out_index < outCapacity) {
        int value = nums1[index1];
        if (value >= threshold || (out_index % stride) == 0) {
            out[out_index++] = value;
            sum += value;
        }
        index1 += stride;
    }

    while (index2 < nums2Size && out_index < outCapacity) {
        int value = nums2[index2];
        if (value >= threshold || (out_index % stride) == 0) {
            out[out_index++] = value;
            sum += value;
        }
        index2 += stride;
    }

    if (reduction_sum != 0) {
        *reduction_sum = sum;
    }

    return out_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_stride_filter_reduce(const int *nums1, int nums1Size, const int *nums2, int nums2Size, int *out, int outCapacity, int stride, int threshold, int *reduction_sum)
{
    int index1 = 0;
    int index2 = 0;
    int out_index = 0;

    if (stride < 1) {
        stride = 1;
    }

    while (index1 < nums1Size && index2 < nums2Size && out_index < outCapacity) {
        int v1 = nums1[index1];
        int v2 = nums2[index2];
        int chosen;

        if (((index1 + index2) & 1) == 0) {
            chosen = (v1 <= v2) ? v1 : v2;
        } else {
            chosen = (v1 >= v2) ? v1 : v2;
        }

        if (chosen >= threshold || (out_index % stride) == 0) {
            out[out_index++] = chosen;
        }

        if (chosen == v1) {
            index1 += stride;
        } else {
            index2 += stride;
        }
    }

    while (index1 < nums1Size && out_index < outCapacity) {
        int value = nums1[index1];
        if (value >= threshold || (out_index % stride) == 0) {
            out[out_index++] = value;
        }
        index1 += stride;
    }

    while (index2 < nums2Size && out_index < outCapacity) {
        int value = nums2[index2];
        if (value >= threshold || (out_index % stride) == 0) {
            out[out_index++] = value;
        }
        index2 += stride;
    }

    int sum = 0;
    for (int i = 0; i < out_index;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(out_index - i));
        vint32m1_t vout = __riscv_vle32_v_i32m1((const int32_t *)(out + i), vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vout, vzero, vl);
        sum += (int)__riscv_vmv_x_s_i32m1_i32(vred);
        i += (int)vl;
    }

    if (reduction_sum != 0) {
        *reduction_sum = sum;
    }

    return out_index;
}
