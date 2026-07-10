/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5364
 * Dataset record id: teacher::codenet_d5924f59fd897cf5_variant_a::grounded_direct_v1
 * sample_id: codenet_d5924f59fd897cf5_variant_a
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
int strided_balance_and_sum(int *arr, int n, int stride, int low, int high, int max_passes)
{
    int pass, i;
    int left = 0;
    int right = n - 1;
    long long sum = 0;

    if (arr == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;
    if (high < low)
    {
        int tmp = high;
        high = low;
        low = tmp;
    }

    for (pass = 0; pass < max_passes && left < right; ++pass)
    {
        int changed = 0;

        for (i = left; i + stride <= right; i += stride)
        {
            if (arr[i] > arr[i + stride])
            {
                int delta = (arr[i] - arr[i + stride]) / 2;
                if (delta == 0) delta = 1;
                arr[i] -= delta;
                arr[i + stride] += delta;
                changed = 1;
            }

            if (arr[i] < low)
            {
                arr[i] = low;
                changed = 1;
            }
            else if (arr[i] > high)
            {
                arr[i] = high;
                changed = 1;
            }
        }

        for (i = right; i - stride >= left; i -= stride)
        {
            if (arr[i - stride] > arr[i])
            {
                int delta = (arr[i - stride] - arr[i]) / 2;
                if (delta == 0) delta = 1;
                arr[i - stride] -= delta;
                arr[i] += delta;
                changed = 1;
            }

            if (arr[i] < low)
            {
                arr[i] = low;
                changed = 1;
            }
            else if (arr[i] > high)
            {
                arr[i] = high;
                changed = 1;
            }
        }

        if (!changed) break;
        left += stride;
        right -= stride;
    }

    for (i = 0; i < n; i += stride) sum += arr[i];
    return (int)sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_balance_and_sum(int *arr, int n, int stride, int low, int high, int max_passes)
{
    int pass, i;
    int left = 0;
    int right = n - 1;

    if (arr == 0 || n <= 0)
        return 0;
    if (stride <= 0)
        stride = 1;
    if (high < low) {
        int tmp = high;
        high = low;
        low = tmp;
    }

    for (pass = 0; pass < max_passes && left < right; ++pass) {
        int changed = 0;

        for (i = left; i + stride <= right; i += stride) {
            if (arr[i] > arr[i + stride]) {
                int delta = (arr[i] - arr[i + stride]) / 2;
                if (delta == 0)
                    delta = 1;
                arr[i] -= delta;
                arr[i + stride] += delta;
                changed = 1;
            }

            if (arr[i] < low) {
                arr[i] = low;
                changed = 1;
            } else if (arr[i] > high) {
                arr[i] = high;
                changed = 1;
            }
        }

        for (i = right; i - stride >= left; i -= stride) {
            if (arr[i - stride] > arr[i]) {
                int delta = (arr[i - stride] - arr[i]) / 2;
                if (delta == 0)
                    delta = 1;
                arr[i - stride] -= delta;
                arr[i] += delta;
                changed = 1;
            }

            if (arr[i] < low) {
                arr[i] = low;
                changed = 1;
            } else if (arr[i] > high) {
                arr[i] = high;
                changed = 1;
            }
        }

        if (!changed)
            break;
        left += stride;
        right -= stride;
    }

    long sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int count = (n - 1) / stride + 1;
    size_t vlacc = __riscv_vsetvl_e64m2((size_t)count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlacc);

    for (int idx = 0; idx < n; ) {
        int remaining = (n - 1 - idx) / stride + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + idx, byte_stride, vl);
        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl);

        idx += (int)vl * stride;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlacc);
    __riscv_vse64_v_i64m1(&sum, vred, 1);

    return (int)sum;
}
