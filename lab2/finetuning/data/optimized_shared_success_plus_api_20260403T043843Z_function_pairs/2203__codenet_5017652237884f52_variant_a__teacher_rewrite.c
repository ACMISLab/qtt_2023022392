/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2203
 * Dataset record id: teacher::codenet_5017652237884f52_variant_a::grounded_direct_v1
 * sample_id: codenet_5017652237884f52_variant_a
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
int reverse_stride_cond_reduce(int *arr, int n, int stride, int threshold) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int total = 0;
    for (int i = 0; i < n / 2; ++i) {
        int left_idx = i * stride;
        int right_idx = (n - 1 - i) * stride;

        int left_val = arr[left_idx];
        int right_val = arr[right_idx];

        arr[left_idx] = right_val;
        arr[right_idx] = left_val;

        if (arr[left_idx] < threshold) {
            arr[left_idx] = threshold - arr[left_idx];
        } else {
            arr[left_idx] -= threshold;
        }

        if (arr[right_idx] < threshold) {
            arr[right_idx] = threshold - arr[right_idx];
        } else {
            arr[right_idx] -= threshold;
        }

        total += arr[left_idx] + arr[right_idx];
    }

    if ((n & 1) != 0) {
        int mid_idx = (n / 2) * stride;
        if (arr[mid_idx] < threshold) {
            arr[mid_idx] = threshold - arr[mid_idx];
        } else {
            arr[mid_idx] -= threshold;
        }
        total += arr[mid_idx];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_cond_reduce(int *arr, int n, int stride, int threshold)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int count = n / 2;
    long byte_stride = (long)stride * (long)sizeof(int);
    int total = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    int step = (int)vlmax;
    int i = 0;

    if (count >= step) {
        int vec_end = count - (count % step);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vth = __riscv_vmv_v_x_i32m1(threshold, vlmax);

        for (; i < vec_end; i += step) {
            int *left_ptr = arr + (long)i * (long)stride;
            int *right_ptr = arr + (long)(n - 1 - i) * (long)stride;

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_ptr, byte_stride, vlmax);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(right_ptr, -byte_stride, vlmax);

            vbool32_t mleft = __riscv_vmslt_vx_i32m1_b32(vright, threshold, vlmax);
            vint32m1_t vleft_lo = __riscv_vrsub_vx_i32m1(vright, threshold, vlmax);
            vint32m1_t vleft_hi = __riscv_vsub_vv_i32m1(vright, vth, vlmax);
            vint32m1_t vleft_out = __riscv_vmerge_vvm_i32m1(vleft_hi, vleft_lo, mleft, vlmax);

            vbool32_t mright = __riscv_vmslt_vx_i32m1_b32(vleft, threshold, vlmax);
            vint32m1_t vright_lo = __riscv_vrsub_vx_i32m1(vleft, threshold, vlmax);
            vint32m1_t vright_hi = __riscv_vsub_vv_i32m1(vleft, vth, vlmax);
            vint32m1_t vright_out = __riscv_vmerge_vvm_i32m1(vright_hi, vright_lo, mright, vlmax);

            __riscv_vsse32_v_i32m1(left_ptr, byte_stride, vleft_out, vlmax);
            __riscv_vsse32_v_i32m1(right_ptr, -byte_stride, vright_out, vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vadd_vv_i32m1(vleft_out, vright_out, vlmax), vlmax);
        }

        vint32m1_t vred =
            __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        __riscv_vse32_v_i32m1(&total, vred, __riscv_vsetvl_e32m1(1));
    }

    for (; i < count; ++i) {
        int left_idx = i * stride;
        int right_idx = (n - 1 - i) * stride;

        int left_val = arr[left_idx];
        int right_val = arr[right_idx];

        arr[left_idx] = right_val;
        arr[right_idx] = left_val;

        if (arr[left_idx] < threshold) {
            arr[left_idx] = threshold - arr[left_idx];
        } else {
            arr[left_idx] -= threshold;
        }

        if (arr[right_idx] < threshold) {
            arr[right_idx] = threshold - arr[right_idx];
        } else {
            arr[right_idx] -= threshold;
        }

        total += arr[left_idx] + arr[right_idx];
    }

    if ((n & 1) != 0) {
        int mid_idx = (n / 2) * stride;
        if (arr[mid_idx] < threshold) {
            arr[mid_idx] = threshold - arr[mid_idx];
        } else {
            arr[mid_idx] -= threshold;
        }
        total += arr[mid_idx];
    }

    return total;
}
