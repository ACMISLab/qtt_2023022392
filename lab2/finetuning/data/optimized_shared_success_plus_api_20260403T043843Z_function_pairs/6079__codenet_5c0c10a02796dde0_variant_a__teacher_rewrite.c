/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6079
 * Dataset record id: teacher::codenet_5c0c10a02796dde0_variant_a::whitelist_strict_v1
 * sample_id: codenet_5c0c10a02796dde0_variant_a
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
int update_strided_window_and_reduce(int *buffer, int length, int stride, int index, int value, int clamp)
{
    if (buffer == 0 || length <= 0 || stride <= 0 || index < 0 || index >= length) {
        return 0;
    }

    buffer[index * stride] = value;

    int i = index;
    while (i > 0) {
        int curr_pos = i * stride;
        int prev_pos = (i - 1) * stride;
        int delta = buffer[curr_pos] - buffer[prev_pos];

        if (delta > clamp) {
            buffer[prev_pos] += delta / 2;
        } else if (delta < -clamp) {
            buffer[prev_pos] -= (-delta) / 2;
        } else {
            break;
        }
        --i;
    }

    int sum = 0;
    i = 0;
    while (i < length) {
        int v = buffer[i * stride];
        if (v > 0) {
            sum += v;
        }
        ++i;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_window_and_reduce(int *buffer, int length, int stride, int index, int value, int clamp)
{
    if (buffer == 0 || length <= 0 || stride <= 0 || index < 0 || index >= length) {
        return 0;
    }

    buffer[index * stride] = value;

    int i = index;
    while (i > 0) {
        int curr_pos = i * stride;
        int prev_pos = (i - 1) * stride;
        int delta = buffer[curr_pos] - buffer[prev_pos];

        if (delta > clamp) {
            buffer[prev_pos] += delta / 2;
        } else if (delta < -clamp) {
            buffer[prev_pos] -= (-delta) / 2;
        } else {
            break;
        }
        --i;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(buffer + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vpos = __riscv_vmax_vx_i32m1(vs, 0, vl);
        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, vpos, vl);
        i += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    int sum;
    __riscv_vse32_v_i32m1((int32_t *)&sum, vres, 1);
    return sum;
}
