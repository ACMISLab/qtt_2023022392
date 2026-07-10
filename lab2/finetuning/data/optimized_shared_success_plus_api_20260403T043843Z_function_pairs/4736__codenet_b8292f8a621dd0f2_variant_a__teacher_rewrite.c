/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4736
 * Dataset record id: teacher::codenet_b8292f8a621dd0f2_variant_a::grounded_direct_v1
 * sample_id: codenet_b8292f8a621dd0f2_variant_a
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
int sorted_insert_stride_reduce(int *arr, int *len, int capacity, int value, int stride, long long *stride_sum)
{
    int left;
    int right;
    int mid;
    int pos;
    int i;
    long long sum;

    if (arr == 0 || len == 0 || stride_sum == 0 || capacity <= 0 || stride <= 0) {
        return -1;
    }
    if (*len < 0 || *len > capacity) {
        return -1;
    }

    left = 0;
    right = *len - 1;
    pos = *len;

    while (left <= right) {
        mid = left + (right - left) / 2;
        if (value > arr[mid]) {
            left = mid + 1;
        } else if (value < arr[mid]) {
            pos = mid;
            right = mid - 1;
        } else {
            sum = 0;
            i = 0;
            while (i < *len) {
                sum += arr[i];
                i += stride;
            }
            *stride_sum = sum;
            return 0;
        }
    }

    if (*len >= capacity) {
        return -2;
    }
    if (pos == *len) {
        pos = left;
    }

    i = *len;
    while (i > pos) {
        arr[i] = arr[i - 1];
        i--;
    }
    arr[pos] = value;
    *len = *len + 1;

    sum = 0;
    i = 0;
    while (i < *len) {
        if (arr[i] > value) {
            sum += (long long)arr[i] - value;
        } else if (arr[i] < 0) {
            sum -= arr[i];
        } else {
            sum += arr[i];
        }
        i += stride;
    }
    *stride_sum = sum;

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sorted_insert_stride_reduce(int *arr, int *len, int capacity, int value, int stride, long long *stride_sum)
{
    int left;
    int right;
    int mid;
    int pos;
    int i;
    long long sum;

    if (arr == 0 || len == 0 || stride_sum == 0 || capacity <= 0 || stride <= 0) {
        return -1;
    }
    if (*len < 0 || *len > capacity) {
        return -1;
    }

    left = 0;
    right = *len - 1;
    pos = *len;

    while (left <= right) {
        mid = left + (right - left) / 2;
        if (value > arr[mid]) {
            left = mid + 1;
        } else if (value < arr[mid]) {
            pos = mid;
            right = mid - 1;
        } else {
            int n = *len;
            int remaining = (n + stride - 1) / stride;
            sum = 0;
            if (remaining > 0) {
                long stride_bytes = (long)stride * (long)sizeof(int);
                const int32_t *base = (const int32_t *)arr;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);
                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);

                    base += (long)vl * (long)stride;
                    remaining -= (int)vl;
                }

                vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vlmax);
                vint64m1_t r = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vlmax);
                sum = (long long)__riscv_vmv_x_s_i64m1_i64(r);
            }
            *stride_sum = sum;
            return 0;
        }
    }

    if (*len >= capacity) {
        return -2;
    }
    if (pos == *len) {
        pos = left;
    }

    {
        int move = *len - pos;
        int end = *len;
        while (move > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)move);
            int start = end - (int)vl;
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + start), vl);
            __riscv_vse32_v_i32m1((int32_t *)(arr + start + 1), v, vl);
            end = start;
            move -= (int)vl;
        }
    }

    arr[pos] = value;
    *len = *len + 1;

    {
        int n = *len;
        int remaining = (n + stride - 1) / stride;
        sum = 0;
        if (remaining > 0) {
            long stride_bytes = (long)stride * (long)sizeof(int);
            const int32_t *base = (const int32_t *)arr;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride_bytes, vl);

                vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(v, value, vl);
                vbool32_t mlt0 = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
                vbool32_t not_mgt = __riscv_vmnot_m_b32(mgt, vl);
                vbool32_t mlt0_eff = __riscv_vmand_mm_b32(mlt0, not_mgt, vl);

                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl);
                vint64m2_t vdiff = __riscv_vsub_vx_i64m2(v64, (int64_t)value, vl);
                vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
                vint64m2_t vneg = __riscv_vsub_vv_i64m2(vzero, v64, vl);

                vint64m2_t vcontrib = v64;
                vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vneg, mlt0_eff, vl);
                vcontrib = __riscv_vmerge_vvm_i64m2(vcontrib, vdiff, mgt, vl);

                vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);

                base += (long)vl * (long)stride;
                remaining -= (int)vl;
            }

            vint64m1_t z = __riscv_vmv_v_x_i64m1(0, vlmax);
            vint64m1_t r = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vlmax);
            sum = (long long)__riscv_vmv_x_s_i64m1_i64(r);
        }
    }

    *stride_sum = sum;
    return 1;
}
