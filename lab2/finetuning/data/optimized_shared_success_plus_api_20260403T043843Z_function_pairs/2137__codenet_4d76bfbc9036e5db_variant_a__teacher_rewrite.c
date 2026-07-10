/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2137
 * Dataset record id: teacher::codenet_4d76bfbc9036e5db_variant_a::grounded_direct_v1
 * sample_id: codenet_4d76bfbc9036e5db_variant_a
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
int stride_window_delta(const int *arr, int length, int target, int stride, int *first_ge)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        if (first_ge != 0) {
            *first_ge = -1;
        }
        return -1;
    }

    int hi = 1;
    while (hi < length && *(arr + hi) < target) {
        hi <<= 1;
    }

    int lo = hi >> 1;
    if (hi >= length) {
        hi = length - 1;
    }

    int left = lo;
    int right = hi;
    int pos = -1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        int v = *(arr + mid);
        if (v >= target) {
            pos = mid;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }

    if (first_ge != 0) {
        *first_ge = pos;
    }

    int score = 0;
    int i = lo;
    while (i <= hi) {
        int v = *(arr + i);
        if (v < target) {
            score += v;
        } else {
            score -= (v - target);
        }
        i += stride;
    }

    i = lo - 1;
    while (i >= 0) {
        int v = *(arr + i);
        if (v < target) {
            score += target - v;
        }
        i -= stride;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_window_delta(const int *arr, int length, int target, int stride, int *first_ge)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        if (first_ge != 0) {
            *first_ge = -1;
        }
        return -1;
    }

    int hi = 1;
    while (hi < length && *(arr + hi) < target) {
        hi <<= 1;
    }

    int lo = hi >> 1;
    if (hi >= length) {
        hi = length - 1;
    }

    int left = lo;
    int right = hi;
    int pos = -1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        int v = *(arr + mid);
        if (v >= target) {
            pos = mid;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }

    if (first_ge != 0) {
        *first_ge = pos;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int count_forward = ((hi - lo) / stride) + 1;
    int start_back = lo - 1;
    int count_back = 0;
    if (start_back >= 0) {
        count_back = (start_back / stride) + 1;
    }

    int count_max = count_forward;
    if (count_back > count_max) {
        count_max = count_back;
    }
    if (count_max <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count_max);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int done_forward = 0;
    while (done_forward < count_forward) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count_forward - done_forward));
        const int32_t *base_ptr = (const int32_t *)(arr + lo + done_forward * stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);
        vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vs, target, vl);
        vacc = __riscv_vadd_vv_i32m1_m(lt, vacc, vs, vl);
        done_forward += (int)vl;
    }

    if (start_back >= 0) {
        int done_back = 0;
        ptrdiff_t neg_byte_stride = -byte_stride;

        while (done_back < count_back) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count_back - done_back));
            const int32_t *base_ptr = (const int32_t *)(arr + start_back - done_back * stride);
            vint32m1_t vs = __riscv_vlse32_v_i32m1(base_ptr, neg_byte_stride, vl);
            vbool32_t lt = __riscv_vmslt_vx_i32m1_b32(vs, target, vl);
            vint32m1_t diff = __riscv_vrsub_vx_i32m1(vs, target, vl);
            vacc = __riscv_vadd_vv_i32m1_m(lt, vacc, diff, vl);
            done_back += (int)vl;
        }
    }

    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(vacc, v_zero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(v_sum);
}
