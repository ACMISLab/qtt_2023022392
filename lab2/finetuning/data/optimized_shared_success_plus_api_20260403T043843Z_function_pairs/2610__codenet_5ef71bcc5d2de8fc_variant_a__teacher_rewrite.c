/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2610
 * Dataset record id: teacher::codenet_5ef71bcc5d2de8fc_variant_a::grounded_direct_v1
 * sample_id: codenet_5ef71bcc5d2de8fc_variant_a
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
int adjust_stride_by_digit_profile(int *data, int length, int stride, int pivot_digits) {
    int updates = 0;
    if (!data || length <= 0 || stride <= 0 || pivot_digits <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        int idx = i * stride;
        int v = data[idx];
        unsigned int mag = (unsigned int)v;

        if (v < 0) {
            mag = (unsigned int)(-(v + 1)) + 1u;
        }

        int digits = 1;
        while (mag >= 10u) {
            mag /= 10u;
            ++digits;
        }

        if (digits < pivot_digits) {
            data[idx] = v + (pivot_digits - digits);
            ++updates;
        } else if (digits > pivot_digits) {
            data[idx] = v - (digits - pivot_digits);
            ++updates;
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adjust_stride_by_digit_profile(int *data, int length, int stride, int pivot_digits)
{
    if (!data || length <= 0 || stride <= 0 || pivot_digits <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vupd = vzero;

    for (int i = 0; i < length; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        const int32_t *base = (const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        const vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        const vint32m1_t xored = __riscv_vxor_vv_i32m1(v, sign, vl);
        const vint32m1_t abs_i = __riscv_vsub_vv_i32m1(xored, sign, vl);
        const vuint32m1_t mag = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 10000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 100000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(mag, 1000000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

        const vint32m1_t vpivot = __riscv_vmv_v_x_i32m1(pivot_digits, vl);
        const vint32m1_t delta = __riscv_vsub_vv_i32m1(vpivot, digits, vl);
        const vint32m1_t vnew = __riscv_vadd_vv_i32m1(v, delta, vl);

        int32_t *out_base = (int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride);
        __riscv_vsse32_v_i32m1(out_base, byte_stride, vnew, vl);

        const vbool32_t mupd = __riscv_vmsne_vx_i32m1_b32(delta, 0, vl);
        vupd = __riscv_vadd_vx_i32m1_m(mupd, vupd, 1, vl);

        i += (int)vl;
    }

    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vupd, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
