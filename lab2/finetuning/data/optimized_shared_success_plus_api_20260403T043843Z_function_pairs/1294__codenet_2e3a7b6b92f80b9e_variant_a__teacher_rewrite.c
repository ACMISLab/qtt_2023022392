/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1294
 * Dataset record id: teacher::codenet_2e3a7b6b92f80b9e_variant_a::grounded_direct_v1
 * sample_id: codenet_2e3a7b6b92f80b9e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int reduce_strided_digit_score(const int *input, int n, int stride, int cutoff, int *state) {
    if (!input || !state || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    int score = 0;

    while (i < n) {
        int v = *(input + i);
        long long mag = (long long)v;
        if (mag < 0) {
            mag = -mag;
        }

        int digits = 1;
        while (mag >= 10) {
            mag /= 10;
            digits++;
        }

        int prev = *(state + i);
        if (digits >= cutoff) {
            *(state + i) = prev + 1;
            score += digits + prev;
        } else {
            *(state + i) = (prev > 0) ? (prev - 1) : 0;
            score -= digits;
        }

        i += stride;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_digit_score(const int *input, int n, int stride, int cutoff, int *state)
{
    if (!input || !state || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = n / stride;
    if ((n % stride) != 0) {
        count += 1;
    }
    if (count <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *in_base = input + (ptrdiff_t)k * (ptrdiff_t)stride;
        int *st_base = state + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t vin;
        vint32m1_t vprev;
        if (stride == 1) {
            vin = __riscv_vle32_v_i32m1((const int32_t *)in_base, vl);
            vprev = __riscv_vle32_v_i32m1((const int32_t *)st_base, vl);
        } else {
            vin = __riscv_vlse32_v_i32m1((const int32_t *)in_base, byte_stride, vl);
            vprev = __riscv_vlse32_v_i32m1((const int32_t *)st_base, byte_stride, vl);
        }

        vint32m1_t sign = __riscv_vsra_vx_i32m1(vin, 31, vl);
        vint32m1_t abs_i = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vin, sign, vl), sign, vl);
        vuint32m1_t abs_u = __riscv_vreinterpret_v_i32m1_u32m1(abs_i);

        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 10000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 100000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);
        m = __riscv_vmsgeu_vx_u32m1_b32(abs_u, 1000000000u, vl);
        digits = __riscv_vadd_vx_i32m1_m(m, digits, 1, vl);

        vbool32_t m_hi = __riscv_vmsge_vx_i32m1_b32(digits, cutoff, vl);

        vint32m1_t vdec = __riscv_vsub_vx_i32m1(vprev, 1, vl);
        vint32m1_t state_lo = __riscv_vmax_vx_i32m1(vdec, 0, vl);
        vint32m1_t state_hi = __riscv_vadd_vx_i32m1(vprev, 1, vl);
        vint32m1_t vstate = __riscv_vadd_vv_i32m1_m(m_hi, state_lo, __riscv_vsub_vv_i32m1(state_hi, state_lo, vl), vl);

        if (stride == 1) {
            __riscv_vse32_v_i32m1((int32_t *)st_base, vstate, vl);
        } else {
            __riscv_vsse32_v_i32m1((int32_t *)st_base, byte_stride, vstate, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg_digits = __riscv_vsub_vv_i32m1(vzero, digits, vl);
        vint32m1_t delta_hi = __riscv_vadd_vv_i32m1(digits, vprev, vl);
        vint32m1_t vdelta = __riscv_vadd_vv_i32m1_m(m_hi, vneg_digits, __riscv_vsub_vv_i32m1(delta_hi, vneg_digits, vl), vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);
        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t out;
    __riscv_vse32_v_i32m1(&out, red, 1);
    return (int)out;
}
