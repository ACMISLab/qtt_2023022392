/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2561
 * Dataset record id: teacher::codenet_5c8e7bb09d6896c7_variant_a::grounded_direct_v1
 * sample_id: codenet_5c8e7bb09d6896c7_variant_a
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
long long stride_digit_reduce(const int *data, int length, int stride, int min_digits)
{
    int i = 0;
    long long acc = 0;

    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    while (i < length) {
        int value = *(data + (long)i * stride);
        unsigned int mag = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;
        int digits = 1;

        while (mag >= 10u) {
            mag /= 10u;
            digits++;
        }

        if (digits >= min_digits) {
            acc += value;
        } else {
            acc -= value;
        }

        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_digit_reduce(const int *data, int length, int stride, int min_digits)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    unsigned int threshold;
    if (min_digits <= 1) {
        threshold = 0u;
    } else if (min_digits >= 11) {
        threshold = 0xFFFFFFFFu;
    } else {
        static const unsigned int pow10[10] = {
            1u,
            10u,
            100u,
            1000u,
            10000u,
            100000u,
            1000000u,
            10000000u,
            100000000u,
            1000000000u,
        };
        threshold = pow10[min_digits - 1];
    }

    const long byte_stride = (long)stride * (long)sizeof(int);

    const unsigned long vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < length) {
        const unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(length - i));
        const int *base = data + (long)i * stride;

        const vint32m1_t v_val = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        const vint32m1_t v_sign = __riscv_vsra_vx_i32m1(v_val, 31, vl);
        const vint32m1_t v_x = __riscv_vxor_vv_i32m1(v_val, v_sign, vl);
        const vint32m1_t v_abs = __riscv_vsub_vv_i32m1(v_x, v_sign, vl);
        const vuint32m1_t v_abs_u = __riscv_vreinterpret_v_i32m1_u32m1(v_abs);

        const vbool32_t m = __riscv_vmsgeu_vx_u32m1_b32(v_abs_u, threshold, vl);

        const vint64m2_t v_val64 = __riscv_vsext_vf2_i64m2(v_val, vl);
        const vint64m2_t v_neg64 = __riscv_vneg_v_i64m2(v_val64, vl);
        const vint64m2_t v_two64 = __riscv_vadd_vv_i64m2(v_val64, v_val64, vl);
        const vint64m2_t v_term = __riscv_vadd_vv_i64m2_tum(m, v_neg64, v_neg64, v_two64, vl);

        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, v_term, vl);

        i += (int)vl;
    }

    const vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);
}
