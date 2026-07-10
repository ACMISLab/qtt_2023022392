/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5400
 * Dataset record id: teacher::codenet_d6d37b0fa9c72ded_variant_a::grounded_direct_v1
 * sample_id: codenet_d6d37b0fa9c72ded_variant_a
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
int partition_stride_reduce(int *arr, int n, int pivot, int stride, long long *reduction)
{
    if (arr == 0 || reduction == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int *left = arr;
    int *right = arr + n - 1;
    long long acc = 0;

    while (left <= right) {
        while (left <= right && *left <= pivot) {
            int idx = (int)(left - arr);
            if ((idx % stride) == 0) {
                acc += *left;
            }
            left++;
        }

        while (left <= right && *right > pivot) {
            int idx = (int)(right - arr);
            if ((idx % stride) == 0) {
                acc -= *right;
            }
            right--;
        }

        if (left < right) {
            int tmp = *left;
            *left = *right;
            *right = tmp;
            left++;
            right--;
        }
    }

    int cut = (int)(left - arr);
    int i = 0;
    while (i < n) {
        int v = arr[i];
        if (v < pivot) {
            acc += (long long)(pivot - v);
            arr[i] = v + 1;
        } else if (v > pivot) {
            acc += (long long)(v - pivot);
            arr[i] = v - 1;
        } else {
            acc += 1;
        }
        i += stride;
    }

    *reduction = acc;
    return cut;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_reduce(int *arr, int n, int pivot, int stride, long long *reduction)
{
    if (arr == 0 || reduction == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int *left = arr;
    int *right = arr + n - 1;
    long long acc = 0;

    while (left <= right) {
        while (left <= right && *left <= pivot) {
            int idx = (int)(left - arr);
            if ((idx % stride) == 0) {
                acc += (long long)(*left);
            }
            left++;
        }

        while (left <= right && *right > pivot) {
            int idx = (int)(right - arr);
            if ((idx % stride) == 0) {
                acc -= (long long)(*right);
            }
            right--;
        }

        if (left < right) {
            int tmp = *left;
            *left = *right;
            *right = tmp;
            left++;
            right--;
        }
    }

    int cut = (int)(left - arr);

    int sample_count = (n - 1) / stride + 1;
    int *base = arr;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t count = (size_t)sample_count;
    size_t vlmax = __riscv_vsetvl_e32m1(count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    size_t processed = 0;

    while (processed + vlmax <= count) {
        size_t vl = vlmax;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, pivot, vl);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(v, pivot, vl);

        vint32m1_t vp = __riscv_vmv_v_x_i32m1(pivot, vl);
        vint32m1_t delta_lt = __riscv_vsub_vv_i32m1(vp, v, vl);
        vint32m1_t delta_gt = __riscv_vsub_vv_i32m1(v, vp, vl);

        vint32m1_t delta = __riscv_vmv_v_x_i32m1(1, vl);
        delta = __riscv_vmerge_vvm_i32m1(delta, delta_lt, lt, vl);
        delta = __riscv_vmerge_vvm_i32m1(delta, delta_gt, gt, vl);

        vint32m1_t v_plus1 = __riscv_vadd_vx_i32m1(v, 1, vl);
        vint32m1_t v_minus1 = __riscv_vsub_vx_i32m1(v, 1, vl);
        vint32m1_t v_out = v;
        v_out = __riscv_vmerge_vvm_i32m1(v_out, v_plus1, lt, vl);
        v_out = __riscv_vmerge_vvm_i32m1(v_out, v_minus1, gt, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, v_out, vl);

        vint64m2_t delta64 = __riscv_vsext_vf2_i64m2(delta, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, delta64, vl);

        processed += vl;
        base += (ptrdiff_t)vl * (ptrdiff_t)stride;
    }

    while (processed < count) {
        int v = *base;
        if (v < pivot) {
            acc += (long long)(pivot - v);
            *base = v + 1;
        } else if (v > pivot) {
            acc += (long long)(v - pivot);
            *base = v - 1;
        } else {
            acc += 1;
        }
        processed += 1;
        base += stride;
    }

    vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_zero, vlmax);
    acc += __riscv_vmv_x_s_i64m1_i64(v_sum);

    *reduction = acc;
    return cut;
}
