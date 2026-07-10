/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5305
 * Dataset record id: teacher::codenet_d2ea84a41294a215_variant_a::grounded_direct_v1
 * sample_id: codenet_d2ea84a41294a215_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int partition_stride_reduce(int *array, int n, int stride, int pivot_index, long long *left_sum, long long *right_sum) {
    if (!array || n <= 0 || stride <= 0 || pivot_index < 0 || pivot_index >= n) {
        return -1;
    }

    int pivot_offset = pivot_index * stride;
    int tmp = array[0];
    array[0] = array[pivot_offset];
    array[pivot_offset] = tmp;

    int pivot = array[0];
    int i = 1;
    int j = n - 1;

    while (i <= j) {
        while (i <= j && array[i * stride] < pivot) {
            i++;
        }
        while (i <= j && array[j * stride] >= pivot) {
            j--;
        }
        if (i < j) {
            int t = array[i * stride];
            array[i * stride] = array[j * stride];
            array[j * stride] = t;
            i++;
            j--;
        }
    }

    tmp = array[0];
    array[0] = array[j * stride];
    array[j * stride] = tmp;

    long long ls = 0;
    long long rs = 0;
    int k = 0;

    while (k < n) {
        int *cell = array + k * stride;
        int v = *cell;

        if (k < j) {
            if (v < 0) {
                v = -v;
                *cell = v;
            }
            ls += (long long)v;
        } else if (k > j) {
            if (v > pivot) {
                *cell = v - pivot;
                v = *cell;
            }
            rs += (long long)v;
        }

        k++;
    }

    if (left_sum) {
        *left_sum = ls;
    }
    if (right_sum) {
        *right_sum = rs;
    }

    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_reduce(int *array, int n, int stride, int pivot_index, long long *left_sum, long long *right_sum)
{
    if (!array || n <= 0 || stride <= 0 || pivot_index < 0 || pivot_index >= n) {
        return -1;
    }

    int pivot_offset = pivot_index * stride;
    int tmp = array[0];
    array[0] = array[pivot_offset];
    array[pivot_offset] = tmp;

    int pivot = array[0];
    int i = 1;
    int j = n - 1;

    while (i <= j) {
        while (i <= j && array[i * stride] < pivot) {
            i++;
        }
        while (i <= j && array[j * stride] >= pivot) {
            j--;
        }
        if (i < j) {
            int t = array[i * stride];
            array[i * stride] = array[j * stride];
            array[j * stride] = t;
            i++;
            j--;
        }
    }

    tmp = array[0];
    array[0] = array[j * stride];
    array[j * stride] = tmp;

    long long ls = 0;
    long long rs = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int k = 0;
    if (j > 0) {
        int remaining = j;
        int32_t *cur = (int32_t *)array;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)cur, byte_stride, vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vl);
            __riscv_vsse32_v_i32m1(cur, byte_stride, vabs, vl);

            vint64m2_t w = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, w, vl);

            remaining -= (int)vl;
            cur += (ptrdiff_t)vl * (ptrdiff_t)stride;
        }

        vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, acc0, vlmax);
        int64_t out[1];
        __riscv_vse64_v_i64m1(out, red, 1);
        ls = (long long)out[0];
    }

    k = j + 1;
    if (k < n) {
        int remaining = n - k;
        int32_t *cur = (int32_t *)(array + (ptrdiff_t)k * (ptrdiff_t)stride);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)cur, byte_stride, vl);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(v, (int32_t)pivot, vl);
            vint32m1_t vsub = __riscv_vsub_vx_i32m1(v, (int32_t)pivot, vl);
            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(v, vsub, mgt, vl);
            __riscv_vsse32_v_i32m1(cur, byte_stride, vnew, vl);

            vint64m2_t w = __riscv_vwadd_vx_i64m2(vnew, 0, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, w, vl);

            remaining -= (int)vl;
            cur += (ptrdiff_t)vl * (ptrdiff_t)stride;
        }

        vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, acc0, vlmax);
        int64_t out[1];
        __riscv_vse64_v_i64m1(out, red, 1);
        rs = (long long)out[0];
    }

    if (left_sum) {
        *left_sum = ls;
    }
    if (right_sum) {
        *right_sum = rs;
    }

    return j;
}
