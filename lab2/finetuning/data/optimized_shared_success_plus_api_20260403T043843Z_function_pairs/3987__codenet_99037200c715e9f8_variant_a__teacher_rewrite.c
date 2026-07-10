/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3987
 * Dataset record id: teacher::codenet_99037200c715e9f8_variant_a::grounded_direct_v1
 * sample_id: codenet_99037200c715e9f8_variant_a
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
int rebalance_stride_sum(int *data, int size, int shrink, int threshold, int stride)
{
    if (data == 0 || size <= 0)
        return 0;
    if (shrink < 2)
        shrink = 2;
    if (stride < 1)
        stride = 1;

    int gap = size / 2;
    if (gap < 1)
        gap = 1;

    int moved = 0;
    while (1) {
        int i = 0;
        while (i + gap < size) {
            int *left = data + i;
            int *right = data + i + gap;
            int diff = *left - *right;

            if (diff > threshold) {
                int delta = (diff - threshold) / 2 + 1;
                *left -= delta;
                *right += delta;
                moved += delta;
            } else if (diff < -threshold) {
                int delta = (-diff - threshold) / 2 + 1;
                *left += delta;
                *right -= delta;
                moved += delta;
            }
            i++;
        }

        if (gap == 1)
            break;
        gap /= shrink;
        if (gap < 1)
            gap = 1;
    }

    int acc = 0;
    int idx = 0;
    while (idx < size) {
        acc += data[idx];
        idx += stride;
    }

    return acc - moved;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_stride_sum(int *data, int size, int shrink, int threshold, int stride)
{
    if (data == 0 || size <= 0)
        return 0;
    if (shrink < 2)
        shrink = 2;
    if (stride < 1)
        stride = 1;

    int gap = size / 2;
    if (gap < 1)
        gap = 1;

    int moved = 0;
    while (1) {
        int i = 0;
        while (i + gap < size) {
            int *left = data + i;
            int *right = data + i + gap;
            int diff = *left - *right;

            if (diff > threshold) {
                int delta = (diff - threshold) / 2 + 1;
                *left -= delta;
                *right += delta;
                moved += delta;
            } else if (diff < -threshold) {
                int delta = (-diff - threshold) / 2 + 1;
                *left += delta;
                *right -= delta;
                moved += delta;
            }
            i++;
        }

        if (gap == 1)
            break;
        gap /= shrink;
        if (gap < 1)
            gap = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t total = ((size_t)size + (size_t)stride - 1) / (size_t)stride;
    size_t vlmax = __riscv_vsetvl_e32m1(total);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t idx = 0;
    size_t stride_sz = (size_t)stride;
    while (idx < (size_t)size) {
        size_t remaining = ((size_t)size - 1 - idx) / stride_sz + 1;
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(data + idx), byte_stride, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vs, vl);
        idx += vl * stride_sz;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);

    int acc = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&acc, vsum, vl1);

    return acc - moved;
}
