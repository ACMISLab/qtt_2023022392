/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3475
 * Dataset record id: teacher::codenet_84291abdce198882_variant_a::grounded_direct_v1
 * sample_id: codenet_84291abdce198882_variant_a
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
int strided_conditional_reduce(const int *input, int *trace, int length, int stride, int anchor_idx) {
    int pos;
    int anchor;
    int accum = 0;

    if (input == 0 || trace == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    anchor = anchor_idx;
    if (anchor < 0) {
        anchor = 0;
    } else if (anchor >= length) {
        anchor = length - 1;
    }

    for (pos = anchor + 1; pos < length; pos += stride) {
        int prev_anchor = anchor;
        int diff = input[pos] - input[prev_anchor];
        accum += diff;

        if (diff >= 0) {
            trace[pos] = accum;
            anchor = pos;
        } else {
            trace[pos] = accum - diff;
            accum -= diff;
            anchor = prev_anchor;
        }
    }

    return accum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_reduce(const int *input, int *trace, int length, int stride, int anchor_idx)
{
    int accum = 0;
    int anchor;
    int start;
    int count;

    if (input == 0 || trace == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    anchor = anchor_idx;
    if (anchor < 0) {
        anchor = 0;
    } else if (anchor >= length) {
        anchor = length - 1;
    }

    start = anchor + 1;
    if (start >= length) {
        return 0;
    }

    const int initial_value = input[anchor];
    int current_max = initial_value;

    count = (length - 1 - start) / stride + 1;
    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            const int *base_in = input + (start + i * stride);
            int *base_out = trace + (start + i * stride);

            vint32m1_t vin = __riscv_vlse32_v_i32m1(base_in, byte_stride, vl);
            vint32m1_t scan = vin;

            for (size_t shift = 1; shift < vl; shift <<= 1) {
                vint32m1_t shifted = scan;
                shifted = __riscv_vslideup_vx_i32m1(shifted, scan, shift, vl);
                scan = __riscv_vmax_vv_i32m1(scan, shifted, vl);
            }

            scan = __riscv_vmax_vx_i32m1(scan, current_max, vl);

            vint32m1_t vout = __riscv_vsub_vx_i32m1(scan, initial_value, vl);
            __riscv_vsse32_v_i32m1(base_out, byte_stride, vout, vl);

            current_max =
                __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(scan, vl - 1, vl));
            accum = current_max - initial_value;

            i += (int)vl;
        }
    }

    return accum;
}
