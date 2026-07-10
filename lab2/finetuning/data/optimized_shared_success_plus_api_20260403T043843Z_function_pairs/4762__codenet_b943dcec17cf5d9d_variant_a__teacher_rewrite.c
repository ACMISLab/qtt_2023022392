/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4762
 * Dataset record id: teacher::codenet_b943dcec17cf5d9d_variant_a::grounded_direct_v1
 * sample_id: codenet_b943dcec17cf5d9d_variant_a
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
int stride_digit_reduce(const int *arr, int n, int stride, int min_digits) {
    int i = 0;
    int score = 0;
    while (i < n) {
        long long value = arr[i * stride];
        if (value < 0) {
            value = -value;
        }

        int digits = 1;
        while (value >= 10) {
            value /= 10;
            digits++;
        }

        if (digits >= min_digits) {
            score += digits;
        } else {
            score -= (min_digits - digits);
        }

        i++;
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_digit_reduce(const int *arr, int n, int stride, int min_digits)
{
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = arr + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(vs, vl);
        vint64m2_t sign = __riscv_vsra_vx_i64m2(v64, 63, vl);
        vint64m2_t vx = __riscv_vxor_vv_i64m2(v64, sign, vl);
        vint64m2_t vabs = __riscv_vsub_vv_i64m2(vx, sign, vl);

        vint64m2_t digits = __riscv_vmv_v_x_i64m2(1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 10, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 100, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 1000, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 10000, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 100000, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 1000000, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 10000000, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 100000000, vl), digits, 1, vl);
        digits = __riscv_vadd_vx_i64m2_m(__riscv_vmsge_vx_i64m2_b32(vabs, 1000000000, vl), digits, 1, vl);

        vint64m2_t delta = digits;
        vbool32_t mask_lt = __riscv_vmslt_vx_i64m2_b32(digits, (int64_t)min_digits, vl);
        delta = __riscv_vsub_vx_i64m2_m(mask_lt, delta, (int64_t)min_digits, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, delta, vl);
        i += (int)vl;
    }

    vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t prefix = vacc;
    for (size_t off = 1; off < vlmax; off <<= 1) {
        vint64m2_t shifted = __riscv_vslideup_vx_i64m2(vzero64, prefix, off, vlmax);
        prefix = __riscv_vadd_vv_i64m2(prefix, shifted, vlmax);
    }
    vint64m2_t sum_v = __riscv_vslidedown_vx_i64m2(prefix, vlmax - 1, vlmax);
    long long score64 = (long long)__riscv_vmv_x_s_i64m2_i64(sum_v);
    return (int)score64;
}
