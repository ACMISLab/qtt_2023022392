/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6049
 * Dataset record id: teacher::codenet_413cc53f1a9883c8_variant_a::whitelist_strict_v1
 * sample_id: codenet_413cc53f1a9883c8_variant_a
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
long long strided_digit_filter_reduce(const int *data, int n, int stride, int threshold, int *marks) {
    if (data == 0 || marks == 0 || n <= 0 || stride <= 0) return 0;
    int i = 0;
    int out = 0;
    long long total = 0;
    while (i < n) {
        long long value = (long long)*(data + i);
        unsigned long long t = (unsigned long long)(value < 0 ? -value : value);
        int digit_sum = 0;
        while (t != 0ULL) {
            digit_sum += (int)(t % 10ULL);
            t /= 10ULL;
        }
        if (digit_sum >= threshold) {
            *(marks + out) = digit_sum;
            total += value;
        } else {
            *(marks + out) = -digit_sum;
            total -= (long long)digit_sum;
        }
        i += stride;
        out++;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_digit_filter_reduce(const int *data, int n, int stride, int threshold, int *marks)
{
    if (data == 0 || marks == 0 || n <= 0 || stride <= 0) return 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int i = 0;
    int out = 0;
    int first_remaining = ((n - 1 - i) / stride) + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)first_remaining);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    while (i < n) {
        int remaining = ((n - 1 - i) / stride) + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t v = __riscv_vlse32_v_i32m1(data + i, byte_stride, vl);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(v, 31, vl);
        vint32m1_t x = __riscv_vxor_vv_i32m1(v, sign, vl);
        vint32m1_t abs_i32 = __riscv_vsub_vv_i32m1(x, sign, vl);
        vuint32m1_t t = __riscv_vreinterpret_v_i32m1_u32m1(abs_i32);

        vuint32m1_t digit_sum = __riscv_vmv_v_x_u32m1(0, vl);
        for (int iter = 0; iter < 10; ++iter) {
            vuint32m1_t rem = __riscv_vremu_vx_u32m1(t, 10u, vl);
            digit_sum = __riscv_vadd_vv_u32m1(digit_sum, rem, vl);
            t = __riscv_vdivu_vx_u32m1(t, 10u, vl);
        }

        vint32m1_t digit = __riscv_vreinterpret_v_u32m1_i32m1(digit_sum);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(digit, threshold, vl);
        vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);

        vint32m1_t marks_v = __riscv_vneg_v_i32m1(digit, vl);
        vint32m1_t two_digit = __riscv_vadd_vv_i32m1(digit, digit, vl);
        marks_v = __riscv_vadd_vv_i32m1_m(m_ge, marks_v, two_digit, vl);
        __riscv_vse32_v_i32m1(marks + out, marks_v, vl);

        vint64m2_t digit64 = __riscv_vsext_vf2_i64m2(digit, vl);
        vint64m2_t contrib = __riscv_vneg_v_i64m2(digit64, vl);
        vint64m2_t value64 = __riscv_vsext_vf2_i64m2(v, vl);
        vint64m2_t delta = __riscv_vadd_vv_i64m2(value64, digit64, vl);
        contrib = __riscv_vadd_vv_i64m2_m(m_ge, contrib, delta, vl);

        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, contrib, vl);

        i += (int)vl * stride;
        out += (int)vl;
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v0, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
