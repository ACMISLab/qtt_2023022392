/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4980
 * Dataset record id: teacher::codenet_c314407f36bdd96c_variant_a::grounded_direct_v1
 * sample_id: codenet_c314407f36bdd96c_variant_a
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
int partition_stride_reduce(int *data, int count, int stride, int pivot, long *sum_lt, long *sum_eq, long *sum_gt)
{
    if (data == 0 || sum_lt == 0 || sum_eq == 0 || sum_gt == 0 || count < 0 || stride <= 0)
        return -1;

    int low = 0;
    int scan = 0;
    int high = count - 1;

    while (scan <= high)
    {
        int scan_off = scan * stride;
        int x = data[scan_off];

        if (x < pivot)
        {
            int low_off = low * stride;
            int t = data[low_off];
            data[low_off] = x;
            data[scan_off] = t;
            low++;
            scan++;
        }
        else if (x > pivot)
        {
            int high_off = high * stride;
            int t = data[high_off];
            data[high_off] = x;
            data[scan_off] = t;
            high--;
        }
        else
        {
            scan++;
        }
    }

    long lt = 0;
    long eq = 0;
    long gt = 0;
    int i = 0;

    while (i < low)
    {
        lt += data[i * stride];
        i++;
    }

    while (i < scan)
    {
        eq += data[i * stride];
        i++;
    }

    while (i < count)
    {
        gt += data[i * stride];
        i++;
    }

    *sum_lt = lt;
    *sum_eq = eq;
    *sum_gt = gt;
    return low;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_reduce(int *data, int count, int stride, int pivot, long *sum_lt, long *sum_eq, long *sum_gt)
{
    if (data == 0 || sum_lt == 0 || sum_eq == 0 || sum_gt == 0 || count < 0 || stride <= 0)
        return -1;

    int low = 0;
    int scan = 0;
    int high = count - 1;

    while (scan <= high)
    {
        int scan_off = scan * stride;
        int x = data[scan_off];

        if (x < pivot)
        {
            int low_off = low * stride;
            int t = data[low_off];
            data[low_off] = x;
            data[scan_off] = t;
            low++;
            scan++;
        }
        else if (x > pivot)
        {
            int high_off = high * stride;
            int t = data[high_off];
            data[high_off] = x;
            data[scan_off] = t;
            high--;
        }
        else
        {
            scan++;
        }
    }

    long lt = 0;
    long eq = 0;
    long gt = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvlmax_e32m1();

    if (low > 0)
    {
        const int *p = data;
        size_t n = (size_t)low;
        size_t idx = 0;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        if (stride == 1)
        {
            while (idx < n)
            {
                size_t vl = __riscv_vsetvl_e32m1(n - idx);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + (ptrdiff_t)idx), vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                idx += vl;
            }
        }
        else
        {
            while (idx < n)
            {
                size_t vl = __riscv_vsetvl_e32m1(n - idx);
                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(p + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                idx += vl;
            }
        }
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        lt = (long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    if (scan > low)
    {
        const int *p = data + (ptrdiff_t)low * (ptrdiff_t)stride;
        size_t n = (size_t)(scan - low);
        size_t idx = 0;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        if (stride == 1)
        {
            while (idx < n)
            {
                size_t vl = __riscv_vsetvl_e32m1(n - idx);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + (ptrdiff_t)idx), vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                idx += vl;
            }
        }
        else
        {
            while (idx < n)
            {
                size_t vl = __riscv_vsetvl_e32m1(n - idx);
                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(p + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                idx += vl;
            }
        }
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        eq = (long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    if (count > scan)
    {
        const int *p = data + (ptrdiff_t)scan * (ptrdiff_t)stride;
        size_t n = (size_t)(count - scan);
        size_t idx = 0;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        if (stride == 1)
        {
            while (idx < n)
            {
                size_t vl = __riscv_vsetvl_e32m1(n - idx);
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + (ptrdiff_t)idx), vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                idx += vl;
            }
        }
        else
        {
            while (idx < n)
            {
                size_t vl = __riscv_vsetvl_e32m1(n - idx);
                vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(p + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, vl);
                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                idx += vl;
            }
        }
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        gt = (long)__riscv_vmv_x_s_i64m1_i64(vred);
    }

    *sum_lt = lt;
    *sum_eq = eq;
    *sum_gt = gt;
    return low;
}
