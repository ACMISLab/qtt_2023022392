/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2440
 * Dataset record id: teacher::codenet_586c93eb825a9530_variant_a::grounded_direct_v1
 * sample_id: codenet_586c93eb825a9530_variant_a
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
int find_strided_deviation(const int *data, int n, int stride, int *pivot_index) {
    if (data == 0 || pivot_index == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    while (left < right) {
        int mid = left + (right - left) / 2;
        int left_span = data[mid] - data[left];
        int right_span = data[right] - data[mid];

        if (left_span <= right_span) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    *pivot_index = left;

    int i = left % stride;
    int ref = data[left];
    int deviation = 0;
    while (i < n) {
        int v = *(data + i);
        if (v >= ref) {
            deviation += v - ref;
        } else {
            deviation += ref - v;
        }
        i += stride;
    }

    return deviation;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_strided_deviation(const int *data, int n, int stride, int *pivot_index)
{
    if (data == 0 || pivot_index == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int left = 0;
    int right = n - 1;
    while (left < right) {
        int mid = left + (right - left) / 2;
        int left_span = data[mid] - data[left];
        int right_span = data[right] - data[mid];

        if (left_span <= right_span) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }

    *pivot_index = left;

    int i = left % stride;
    int ref = data[left];
    int deviation = 0;

    if (i < n) {
        int count = 1 + (n - 1 - i) / stride;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const int32_t *base = (const int32_t *)data + i;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int k = 0; k < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
            vint32m1_t v = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(v, (int32_t)ref, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
            k += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        deviation = __riscv_vmv_x_s_i32m1_i32(vsum);
    }

    return deviation;
}
