/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2602
 * Dataset record id: teacher::codenet_5ead54eb6c2c7cb7_variant_a::grounded_direct_v1
 * sample_id: codenet_5ead54eb6c2c7cb7_variant_a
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
int reduce_stride_digits(const int *src, int *digit_out, int n, int stride, int min_digits) {
    int i = 0;
    int total = 0;

    if (!src || !digit_out || n <= 0 || stride <= 0) {
        return 0;
    }

    while (i < n) {
        int v = src[i * stride];
        unsigned int mag = (unsigned int)v;
        int digits = 1;

        if (v < 0) {
            mag = 0u - mag;
        }

        while (mag >= 10u) {
            mag /= 10u;
            digits++;
        }

        digit_out[i] = digits;

        if (digits >= min_digits) {
            total += v;
        } else if (v > 0) {
            total += v / 2;
        } else {
            total -= v;
        }

        i++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_digits(const int *src, int *digit_out, int n, int stride, int min_digits)
{
    if (!src || !digit_out || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    size_t i = 0;
    size_t vec_end = ((size_t)n / vl) * vl;

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

    for (; i < vec_end; i += vl) {
        const int32_t *src_base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vs);
        vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
        vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;
        vint32m1_t vdigits_inc;

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        m = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
        vdigits_inc = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vdigits = __riscv_vmerge_vvm_i32m1(vdigits, vdigits_inc, m, vl);

        __riscv_vse32_v_i32m1((int32_t *)(digit_out + (ptrdiff_t)i), vdigits, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdigits, min_digits, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vs, 1, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t valt = __riscv_vmerge_vvm_i32m1(vneg, vhalf, m_pos, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vs, valt, m_lt, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int total = __riscv_vmv_x_s_i32m1_i32(vres);

    for (; i < (size_t)n; ++i) {
        int v = src[(ptrdiff_t)i * (ptrdiff_t)stride];
        unsigned int mag = (unsigned int)v;
        if (v < 0) {
            mag = 0u - mag;
        }

        int digits = 1;
        digits += (mag >= 10u);
        digits += (mag >= 100u);
        digits += (mag >= 1000u);
        digits += (mag >= 10000u);
        digits += (mag >= 100000u);
        digits += (mag >= 1000000u);
        digits += (mag >= 10000000u);
        digits += (mag >= 100000000u);
        digits += (mag >= 1000000000u);

        digit_out[i] = digits;

        if (digits >= min_digits) {
            total += v;
        } else if (v > 0) {
            total += v / 2;
        } else {
            total -= v;
        }
    }

    return total;
}
