/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4770
 * Dataset record id: teacher::codenet_b97fd18b8029acff_variant_a::grounded_direct_v1
 * sample_id: codenet_b97fd18b8029acff_variant_a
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
int accumulate_weighted_tail(const int *values, const int *weights, int n, int target, int stride, int *first_ge_index)
{
    if (first_ge_index == 0) {
        return 0;
    }
    if (values == 0 || weights == 0 || n <= 0 || stride <= 0) {
        *first_ge_index = -1;
        return 0;
    }

    int left = 0;
    int right = n;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (values[mid] < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    *first_ge_index = left;

    int i = left;
    int acc = 0;
    while (i < n) {
        int v = values[i];
        int w = weights[i];
        if (v >= target) {
            acc += v * w;
        } else {
            acc -= (target - v) * w;
        }
        i += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_weighted_tail(const int *values, const int *weights, int n, int target, int stride, int *first_ge_index)
{
    if (first_ge_index == 0) {
        return 0;
    }
    if (values == 0 || weights == 0 || n <= 0 || stride <= 0) {
        *first_ge_index = -1;
        return 0;
    }

    int left = 0;
    int right = n;
    while (left < right) {
        int mid = left + (right - left) / 2;
        if (values[mid] < target) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    *first_ge_index = left;

    int acc = 0;
    int remaining = n - left;
    if (remaining <= 0) {
        return acc;
    }

    int count = (remaining + stride - 1) / stride;
    const int *vptr = values + left;
    const int *wptr = weights + left;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int processed = 0;
    while (processed + (int)vlmax <= count) {
        vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)vptr, byte_stride, vlmax);
        vint32m1_t vw = __riscv_vlse32_v_i32m1((const int32_t *)wptr, byte_stride, vlmax);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vv, target, vlmax);
        vint32m1_t vterm = __riscv_vsub_vx_i32m1_m(m_lt, vv, target, vlmax);

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vterm, vw, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vprod, vlmax);

        processed += (int)vlmax;
        vptr += (ptrdiff_t)vlmax * (ptrdiff_t)stride;
        wptr += (ptrdiff_t)vlmax * (ptrdiff_t)stride;
    }

    if (processed) {
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1((int32_t *)&acc, vred, 1);
    }

    int tail = count - processed;
    while (tail-- > 0) {
        int v = *vptr;
        int w = *wptr;
        acc += (v >= target) ? (v * w) : ((v - target) * w);
        vptr += stride;
        wptr += stride;
    }

    return acc;
}
