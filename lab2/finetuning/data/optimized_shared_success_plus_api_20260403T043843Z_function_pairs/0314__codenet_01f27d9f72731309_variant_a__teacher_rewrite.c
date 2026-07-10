/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0314
 * Dataset record id: teacher::codenet_01f27d9f72731309_variant_a::grounded_direct_v1
 * sample_id: codenet_01f27d9f72731309_variant_a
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
int stride_digit_filter_sum(const int *input, int length, int stride, int threshold, int *marks) {
    int i = 0;
    long long total = 0;

    if (!input || !marks || length <= 0 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        int value = *(input + (long long)i * stride);
        long long mag = value;
        int digits = 1;

        if (mag < 0) {
            mag = -mag;
        }

        while (mag >= 10) {
            mag /= 10;
            digits++;
        }

        if (digits >= threshold) {
            marks[i] = digits;
            total += value;
        } else {
            marks[i] = -digits;
            total -= digits;
        }

        i++;
    }

    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_digit_filter_sum(const int *input, int length, int stride, int threshold, int *marks)
{
    int i = 0;
    long long total = 0;

    if (!input || !marks || length <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t v_in = __riscv_vlse32_v_i32m1(input + (long long)i * (long long)stride, byte_stride, vl);
        vint64m2_t v_val64 = __riscv_vwadd_vx_i64m2(v_in, 0, vl);

        vint64m2_t v_sign = __riscv_vsra_vx_i64m2(v_val64, 63, vl);
        vint64m2_t v_mag = __riscv_vsub_vv_i64m2(__riscv_vxor_vv_i64m2(v_val64, v_sign, vl), v_sign, vl);

        vint32m1_t v_digits = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t m;

        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 9999999, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 99999999, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);
        m = __riscv_vmsgt_vx_i64m2_b32(v_mag, 999999999, vl);
        v_digits = __riscv_vadd_vx_i32m1_m(m, v_digits, 1, vl);

        vbool32_t m_fail = __riscv_vmslt_vx_i32m1_b32(v_digits, threshold, vl);

        vint32m1_t v_marks = v_digits;
        vint32m1_t v_marks_delta = __riscv_vmul_vx_i32m1(v_digits, -2, vl);
        v_marks = __riscv_vadd_vv_i32m1_m(m_fail, v_marks, v_marks_delta, vl);
        __riscv_vse32_v_i32m1(marks + i, v_marks, vl);

        vint64m2_t v_digits64 = __riscv_vwadd_vx_i64m2(v_digits, 0, vl);
        vint64m2_t v_neg_digits64 = __riscv_vneg_v_i64m2(v_digits64, vl);
        vint64m2_t v_delta = __riscv_vsub_vv_i64m2(v_neg_digits64, v_val64, vl);
        vint64m2_t v_contrib = __riscv_vadd_vv_i64m2_m(m_fail, v_val64, v_delta, vl);

        vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(v_contrib, v_zero, vl);
        total += __riscv_vmv_x_s_i64m1_i64(v_sum);

        i += (int)vl;
    }

    return (int)total;
}
