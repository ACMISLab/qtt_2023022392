/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6054
 * Dataset record id: teacher::codenet_446fc6db33e8459d_variant_a::whitelist_strict_v1
 * sample_id: codenet_446fc6db33e8459d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int strided_reduce_update_digits(const int *src, int n, int stride, int *digits, int used, int scale) {
    long long reduction = 0;
    int i = 0;

    if (stride <= 0 || used < 0 || scale < 0) {
        return 0;
    }

    while (i < n) {
        int v = *(src + i * stride);
        if (v >= 0) {
            reduction += v;
        } else {
            reduction -= v;
        }
        i++;
    }

    long long carry = reduction;
    i = 0;
    while (i < used) {
        long long cur = (long long)digits[i] * (long long)scale + carry;
        if (cur >= 0) {
            digits[i] = (int)(cur % 10);
            carry = cur / 10;
        } else {
            long long borrow = (-cur + 9) / 10;
            digits[i] = (int)(cur + borrow * 10);
            carry = -borrow;
        }
        i++;
    }

    while (carry > 0) {
        digits[used] = (int)(carry % 10);
        carry /= 10;
        used++;
    }

    while (used > 1 && digits[used - 1] == 0) {
        used--;
    }

    if (used == 0) {
        digits[0] = 0;
        used = 1;
    }

    return used;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_reduce_update_digits(const int *src, int n, int stride, int *digits, int used, int scale)
{
    long long reduction = 0;
    int i = 0;

    if (stride <= 0 || used < 0 || scale < 0) {
        return 0;
    }

    if (n > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

        while (i < n) {
            size_t remaining = (size_t)(n - i);
            vbool32_t mask = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

            const int *base = src + (ptrdiff_t)i * (ptrdiff_t)stride;
            vint32m1_t vtmp = __riscv_vlse32_v_i32m1_m(mask, base, byte_stride, vl);
            vint32m1_t v = __riscv_vmerge_vvm_i32m1(vzero32, vtmp, mask, vl);
            vint64m2_t w = __riscv_vsext_vf2_i64m2(v, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(w, 0, vl);
            vint64m2_t wneg = __riscv_vneg_v_i64m2(w, vl);
            w = __riscv_vmerge_vvm_i64m2(w, wneg, mneg, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, w, vl);

            i += (int)vl;
        }

        vint64m1_t red_init = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, red_init, vl);
        reduction = __riscv_vmv_x_s_i64m1_i64(red);
    }

    long long carry = reduction;
    i = 0;
    while (i < used) {
        long long cur = (long long)digits[i] * (long long)scale + carry;
        if (cur >= 0) {
            digits[i] = (int)(cur % 10);
            carry = cur / 10;
        } else {
            long long borrow = (-cur + 9) / 10;
            digits[i] = (int)(cur + borrow * 10);
            carry = -borrow;
        }
        i++;
    }

    while (carry > 0) {
        digits[used] = (int)(carry % 10);
        carry /= 10;
        used++;
    }

    while (used > 1 && digits[used - 1] == 0) {
        used--;
    }

    if (used == 0) {
        digits[0] = 0;
        used = 1;
    }

    return used;
}
