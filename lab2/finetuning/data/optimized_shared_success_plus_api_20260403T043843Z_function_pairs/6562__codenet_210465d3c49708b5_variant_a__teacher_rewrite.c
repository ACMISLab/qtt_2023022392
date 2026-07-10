/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6562
 * Dataset record id: teacher::codenet_210465d3c49708b5_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_210465d3c49708b5_variant_a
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
int upsert_stride_value_and_sum(int *arr, int capacity, int *len, int value, int stride, int *sum_out) {
    if (arr == 0 || len == 0 || sum_out == 0 || capacity <= 0 || stride <= 0 || *len < 0) {
        return -1;
    }

    int logical_len = *len;
    int found_pos = -1;

    for (int i = 0; i < logical_len; ++i) {
        int pos = i * stride;
        if (pos >= capacity) {
            logical_len = i;
            break;
        }
        if (arr[pos] == value) {
            found_pos = pos;
            break;
        }
    }

    if (found_pos >= 0) {
        if (arr[found_pos] <= value) {
            arr[found_pos] += 1;
        } else {
            arr[found_pos] -= 1;
        }
    } else {
        int insert_pos = logical_len * stride;
        if (insert_pos >= capacity) {
            return -2;
        }
        arr[insert_pos] = value;
        logical_len += 1;
    }

    int total = 0;
    for (int i = 0; i < logical_len; ++i) {
        int pos = i * stride;
        if (pos >= capacity) {
            break;
        }
        total += arr[pos];
    }

    *len = logical_len;
    *sum_out = total;
    return found_pos >= 0 ? 0 : 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int upsert_stride_value_and_sum(int *arr, int capacity, int *len, int value, int stride, int *sum_out)
{
    if (arr == 0 || len == 0 || sum_out == 0 || capacity <= 0 || stride <= 0 || *len < 0) {
        return -1;
    }

    int logical_len = *len;
    int found_pos = -1;

    for (int i = 0; i < logical_len; ++i) {
        int pos = i * stride;
        if (pos >= capacity) {
            logical_len = i;
            break;
        }
        if (arr[pos] == value) {
            found_pos = pos;
            break;
        }
    }

    if (found_pos >= 0) {
        if (arr[found_pos] <= value) {
            arr[found_pos] += 1;
        } else {
            arr[found_pos] -= 1;
        }
    } else {
        int insert_pos = logical_len * stride;
        if (insert_pos >= capacity) {
            return -2;
        }
        arr[insert_pos] = value;
        logical_len += 1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    int count = logical_len;
    int max_count = (capacity - 1) / stride + 1;
    if (count > max_count) {
        count = max_count;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(arr + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrs = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int total = __riscv_vmv_x_s_i32m1_i32(vrs);

    *len = logical_len;
    *sum_out = total;
    return found_pos >= 0 ? 0 : 1;
}
