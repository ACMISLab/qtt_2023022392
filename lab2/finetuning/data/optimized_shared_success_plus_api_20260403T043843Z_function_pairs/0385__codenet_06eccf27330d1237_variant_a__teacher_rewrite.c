/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0385
 * Dataset record id: teacher::codenet_06eccf27330d1237_variant_a::grounded_direct_v1
 * sample_id: codenet_06eccf27330d1237_variant_a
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
int partition_stride_adjust_sum(int *x, int n, int pivot_idx, int stride, int bias, long *reduced_sum) {
    if (x == 0 || reduced_sum == 0 || n <= 0) {
        return -1;
    }

    if (pivot_idx < 0) {
        pivot_idx = 0;
    } else if (pivot_idx >= n) {
        pivot_idx = n - 1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int pivot = x[pivot_idx];
    int left = 0;
    int right = n - 1;

    while (left <= right) {
        while (left < n && x[left] > pivot) {
            left++;
        }
        while (right >= 0 && x[right] <= pivot) {
            right--;
        }
        if (left < right) {
            int t = x[left];
            x[left] = x[right];
            x[right] = t;
            left++;
            right--;
        }
    }

    long acc = 0;
    int k = 0;
    while (k < n) {
        int *px = x + k;
        if (*px < pivot) {
            *px += bias;
        } else if (*px > pivot) {
            *px -= bias;
        }
        acc += (long)(*px);
        k += stride;
    }

    *reduced_sum = acc;
    return left;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_adjust_sum(int *x, int n, int pivot_idx, int stride, int bias, long *reduced_sum)
{
    if (x == 0 || reduced_sum == 0 || n <= 0) {
        return -1;
    }

    if (pivot_idx < 0) {
        pivot_idx = 0;
    } else if (pivot_idx >= n) {
        pivot_idx = n - 1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int pivot = x[pivot_idx];
    int left = 0;
    int right = n - 1;

    while (left <= right) {
        while (left < n && x[left] > pivot) {
            left++;
        }
        while (right >= 0 && x[right] <= pivot) {
            right--;
        }
        if (left < right) {
            int t = x[left];
            x[left] = x[right];
            x[right] = t;
            left++;
            right--;
        }
    }

    long acc = 0;
    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - i));

        __riscv_vsetvl_e32m1(vl);
        vint32m1_t v = __riscv_vlse32_v_i32m1(x + (ptrdiff_t)i * stride, byte_stride, vl);

        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(v, pivot, vl);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(v, pivot, vl);

        v = __riscv_vadd_vx_i32m1_m(lt, v, bias, vl);
        v = __riscv_vsub_vx_i32m1_m(gt, v, bias, vl);
        __riscv_vsse32_v_i32m1(x + (ptrdiff_t)i * stride, byte_stride, v, vl);

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t red = __riscv_vwredsum_vs_i32m1_i64m1(v, z, vl);
        acc += (long)__riscv_vmv_x_s_i64m1_i64(red);

        i += (int)vl;
    }

    *reduced_sum = acc;
    return left;
}
