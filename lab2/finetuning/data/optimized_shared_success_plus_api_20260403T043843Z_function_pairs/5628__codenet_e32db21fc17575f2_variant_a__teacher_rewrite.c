/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5628
 * Dataset record id: teacher::codenet_e32db21fc17575f2_variant_a::grounded_direct_v1
 * sample_id: codenet_e32db21fc17575f2_variant_a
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
int reduce_strided_digit_scores(const int *x, int n, int stride, int offset, int limit, int *tag) {
    int total = 0;
    int accepted = 0;

    for (int i = 0; i < n; ++i) {
        int v = x[i * stride] + offset;
        unsigned long long mag = (v < 0) ? (unsigned long long)(-(long long)v) : (unsigned long long)v;
        int digits = 1;

        while (mag >= 10ULL) {
            mag /= 10ULL;
            ++digits;
        }

        if (digits >= limit) {
            total += v;
            ++accepted;
            if (tag) {
                tag[i] = digits;
            }
        } else {
            total -= digits;
            if (tag) {
                tag[i] = 0;
            }
        }
    }

    return total + accepted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_digit_scores(const int *x, int n, int stride, int offset, int limit, int *tag) {
    if (n <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t nn = (size_t)n;
    size_t vl = __riscv_vsetvl_e32m1(nn);

    size_t i = 0;
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    if (tag) {
        for (; i + vl <= nn; i += vl) {
            const int32_t *px = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride);
            vint32m1_t vx = __riscv_vlse32_v_i32m1(px, byte_stride, vl);
            vint32m1_t vv = __riscv_vadd_vx_i32m1(vx, (int32_t)offset, vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(vv, 31, vl);
            vint32m1_t abs_v = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, sign, vl), sign, vl);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 10, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 100, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 1000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 10000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 100000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 1000000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 10000000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 100000000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 1000000000, vl), vl), vl);

            vbool32_t abs_neg = __riscv_vmslt_vx_i32m1_b32(abs_v, 0, vl);
            digits = __riscv_vmerge_vxm_i32m1(digits, 10, abs_neg, vl);

            vbool32_t accept = __riscv_vmsge_vx_i32m1_b32(digits, limit, vl);

            vint32m1_t neg_digits = __riscv_vsub_vv_i32m1(vzero, digits, vl);
            vint32m1_t vplus1 = __riscv_vadd_vx_i32m1(vv, 1, vl);
            vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(neg_digits, vplus1, accept, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, contrib, vl);

            vint32m1_t vtag = __riscv_vmerge_vvm_i32m1(vzero, digits, accept, vl);
            __riscv_vse32_v_i32m1((int32_t *)(tag + i), vtag, vl);
        }
    } else {
        for (; i + vl <= nn; i += vl) {
            const int32_t *px = (const int32_t *)(x + (ptrdiff_t)i * (ptrdiff_t)stride);
            vint32m1_t vx = __riscv_vlse32_v_i32m1(px, byte_stride, vl);
            vint32m1_t vv = __riscv_vadd_vx_i32m1(vx, (int32_t)offset, vl);

            vint32m1_t sign = __riscv_vsra_vx_i32m1(vv, 31, vl);
            vint32m1_t abs_v = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vv, sign, vl), sign, vl);

            vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 10, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 100, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 1000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 10000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 100000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 1000000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 10000000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 100000000, vl), vl), vl);
            digits = __riscv_vadd_vv_i32m1(digits, __riscv_vmerge_vxm_i32m1(vzero, 1, __riscv_vmsge_vx_i32m1_b32(abs_v, 1000000000, vl), vl), vl);

            vbool32_t abs_neg = __riscv_vmslt_vx_i32m1_b32(abs_v, 0, vl);
            digits = __riscv_vmerge_vxm_i32m1(digits, 10, abs_neg, vl);

            vbool32_t accept = __riscv_vmsge_vx_i32m1_b32(digits, limit, vl);

            vint32m1_t neg_digits = __riscv_vsub_vv_i32m1(vzero, digits, vl);
            vint32m1_t vplus1 = __riscv_vadd_vx_i32m1(vv, 1, vl);
            vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(neg_digits, vplus1, accept, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, contrib, vl);
        }
    }

    int sum_tail = 0;
    if (tag) {
        for (; i < nn; ++i) {
            int v = x[(ptrdiff_t)i * (ptrdiff_t)stride] + offset;
            unsigned long long mag = (v < 0) ? (unsigned long long)(-(long long)v) : (unsigned long long)v;

            int digits;
            if (mag >= 1000000000ULL) digits = 10;
            else if (mag >= 100000000ULL) digits = 9;
            else if (mag >= 10000000ULL) digits = 8;
            else if (mag >= 1000000ULL) digits = 7;
            else if (mag >= 100000ULL) digits = 6;
            else if (mag >= 10000ULL) digits = 5;
            else if (mag >= 1000ULL) digits = 4;
            else if (mag >= 100ULL) digits = 3;
            else if (mag >= 10ULL) digits = 2;
            else digits = 1;

            if (digits >= limit) {
                sum_tail += v + 1;
                tag[i] = digits;
            } else {
                sum_tail -= digits;
                tag[i] = 0;
            }
        }
    } else {
        for (; i < nn; ++i) {
            int v = x[(ptrdiff_t)i * (ptrdiff_t)stride] + offset;
            unsigned long long mag = (v < 0) ? (unsigned long long)(-(long long)v) : (unsigned long long)v;

            int digits;
            if (mag >= 1000000000ULL) digits = 10;
            else if (mag >= 100000000ULL) digits = 9;
            else if (mag >= 10000000ULL) digits = 8;
            else if (mag >= 1000000ULL) digits = 7;
            else if (mag >= 100000ULL) digits = 6;
            else if (mag >= 10000ULL) digits = 5;
            else if (mag >= 1000ULL) digits = 4;
            else if (mag >= 100ULL) digits = 3;
            else if (mag >= 10ULL) digits = 2;
            else digits = 1;

            if (digits >= limit) {
                sum_tail += v + 1;
            } else {
                sum_tail -= digits;
            }
        }
    }

    vint32m1_t vsum_r = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int32_t sum_vec = 0;
    size_t one = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&sum_vec, vsum_r, one);

    return (int)sum_vec + sum_tail;
}
