/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5787
 * Dataset record id: teacher::codenet_f0c36517edd0de6f_variant_a::grounded_direct_v1
 * sample_id: codenet_f0c36517edd0de6f_variant_a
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
int selective_stride_prefix_sum(const int *input, int length, int start, int stride, int clamp, int *prefix_out) {
    int total = 0;
    int out_idx = 0;
    int i;

    if (input == 0 || length <= 0 || stride <= 0 || start < 0 || start >= length) {
        return 0;
    }

    for (i = start; i < length; i += stride) {
        int v = *(input + i);
        if (v > clamp) {
            total += clamp;
        } else if (v < -clamp) {
            total -= clamp;
        } else {
            total += v;
        }

        if (prefix_out != 0) {
            prefix_out[out_idx] = total;
        }
        out_idx++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_stride_prefix_sum(const int *input, int length, int start, int stride, int clamp, int *prefix_out)
{
    int total = 0;
    int out_idx = 0;

    if (input == 0 || length <= 0 || stride <= 0 || start < 0 || start >= length) {
        return 0;
    }

    int count = (length - 1 - start) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int *src = input + start + idx * stride;

        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)src, byte_stride, vl);
        vint32m1_t vpos = __riscv_vmv_v_x_i32m1((int32_t)clamp, vl);
        vint32m1_t vneg = __riscv_vmv_v_x_i32m1((int32_t)(-clamp), vl);
        vint32m1_t vclamped = __riscv_vmin_vv_i32m1(__riscv_vmax_vv_i32m1(vs, vneg, vl), vpos, vl);

        vint32m1_t vscan = vclamped;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vscan, off, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vshift, vl);
        }

        vint32m1_t vbase = __riscv_vmv_v_x_i32m1((int32_t)total, vl);
        vint32m1_t vout = __riscv_vadd_vv_i32m1(vscan, vbase, vl);

        if (prefix_out != 0) {
            __riscv_vse32_v_i32m1((int32_t *)(prefix_out + out_idx), vout, vl);
        }

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, (size_t)(vl - 1), vl);
        total = (int)__riscv_vmv_x_s_i32m1_i32(vlast);
        out_idx += (int)vl;

        idx += (int)vl;
    }

    return total;
}
