/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4260
 * Dataset record id: teacher::codenet_a3a9ee0b82ef2b60_variant_a::grounded_direct_v1
 * sample_id: codenet_a3a9ee0b82ef2b60_variant_a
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
long long partition_stride_reduce(int *arr, int n, int pivot, int stride)
{
    int left = 0;
    int right = n - 1;
    long long sum = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (left <= right) {
        while (left <= right && arr[left] <= pivot) {
            left++;
        }
        while (left <= right && arr[right] > pivot) {
            right--;
        }
        if (left < right) {
            int t = arr[left];
            arr[left] = arr[right];
            arr[right] = t;
            left++;
            right--;
        }
    }

    left = 0;
    while (left < n) {
        int v = arr[left];
        if (v > pivot) {
            sum += (long long)(v - pivot);
            arr[left] = v - 1;
        } else {
            sum -= (long long)(pivot - v);
            arr[left] = v + 1;
        }
        left += stride;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long partition_stride_reduce(int *arr, int n, int pivot, int stride)
{
    int left = 0;
    int right = n - 1;
    long long sum = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (left <= right) {
        while (left <= right && arr[left] <= pivot) {
            left++;
        }
        while (left <= right && arr[right] > pivot) {
            right--;
        }
        if (left < right) {
            int t = arr[left];
            arr[left] = arr[right];
            arr[right] = t;
            left++;
            right--;
        }
    }

    {
        int total = (n - 1) / stride + 1;
        int processed = 0;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)total);
        vint64m2_t sum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (processed < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - processed));
            int *base = arr + (ptrdiff_t)processed * (ptrdiff_t)stride;

            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vint32m1_t diff = __riscv_vsub_vx_i32m1(v, pivot, vl);
            vint64m2_t diff64 = __riscv_vwadd_vx_i64m2(diff, 0, vl);
            sum_acc = __riscv_vadd_vv_i64m2(sum_acc, diff64, vl);

            vbool32_t mask_gt = __riscv_vmsgt_vx_i32m1_b32(v, pivot, vl);
            vint32m1_t v_minus = __riscv_vsub_vx_i32m1(v, 1, vl);
            vint32m1_t v_plus = __riscv_vadd_vx_i32m1(v, 1, vl);
            vint32m1_t v_new = __riscv_vmerge_vvm_i32m1(v_plus, v_minus, mask_gt, vl);
            __riscv_vsse32_v_i32m1(base, byte_stride, v_new, vl);

            processed += (int)vl;
        }

        vint64m1_t red_init = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(sum_acc, red_init, vlmax);
        sum = (long long)__riscv_vmv_x_s_i64m1_i64(red);
    }

    return sum;
}
