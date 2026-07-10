/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1560
 * Dataset record id: teacher::codenet_37ad3935c5b3377f_variant_a::grounded_direct_v1
 * sample_id: codenet_37ad3935c5b3377f_variant_a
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
int stride_partition_reduce(int *arr, int n, int stride, int pivot) {
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    int i = 0;
    int score = 0;

    while (i <= right) {
        int *cur = arr + i;
        int v = *cur;

        if (v < pivot) {
            int tmp = arr[left];
            arr[left] = v;
            *cur = tmp;
            score += pivot - v;
            left++;
            i += stride;
            if (i < left) {
                i = left;
            }
        } else if (v > pivot) {
            int tmp = arr[right];
            arr[right] = v;
            *cur = tmp;
            score -= v - pivot;
            right--;
        } else {
            score += v;
            i += stride;
            if (i < left) {
                i = left;
            }
        }
    }

    while (left <= right) {
        score += arr[left];
        left++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_partition_reduce(int *arr, int n, int stride, int pivot)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    int i = 0;
    int score = 0;

    while (i <= right) {
        int *cur = arr + i;
        int v = *cur;

        if (v < pivot) {
            int tmp = arr[left];
            arr[left] = v;
            *cur = tmp;
            score += pivot - v;
            left++;
            i += stride;
            if (i < left) {
                i = left;
            }
        } else if (v > pivot) {
            int tmp = arr[right];
            arr[right] = v;
            *cur = tmp;
            score -= v - pivot;
            right--;
        } else {
            score += v;
            i += stride;
            if (i < left) {
                i = left;
            }
        }
    }

    if (left <= right) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)(right - left + 1));
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (left <= right) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(right - left + 1));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + left), vl);
            vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, v, vl);
            left += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        score += (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    return score;
}
