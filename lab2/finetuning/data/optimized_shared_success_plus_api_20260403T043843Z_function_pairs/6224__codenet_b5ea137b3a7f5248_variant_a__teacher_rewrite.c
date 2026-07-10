/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6224
 * Dataset record id: teacher::codenet_b5ea137b3a7f5248_variant_a::whitelist_strict_v1
 * sample_id: codenet_b5ea137b3a7f5248_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long mirror_stride_blend(int *arr, int n, int stride, int limit)
{
    int left;
    int right;
    int cap;
    long long reduced;

    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    cap = limit;
    if (cap < 0) {
        cap = -cap;
    }

    left = 0;
    right = (n - 1) * stride;
    reduced = 0;

    while (left <= right) {
        int lv = arr[left];
        int rv = arr[right];
        int delta = lv - rv;

        if (delta < 0) {
            delta = -delta;
        }

        if (delta > cap) {
            arr[left] = lv - cap;
            arr[right] = rv + cap;
        } else {
            arr[left] = lv + delta;
            arr[right] = rv - delta;
        }

        reduced += arr[left];
        if (left != right) {
            reduced += arr[right];
        }

        left += stride;
        right -= stride;
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long mirror_stride_blend(int *arr, int n, int stride, int limit)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int cap = limit;
    if (cap < 0) {
        cap = -cap;
    }

    long long reduced = 0;

    const int pairs = n / 2;
    if (pairs > 0) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        const ptrdiff_t byte_stride_neg = -byte_stride;

        int32_t *pl = (int32_t *)(arr + 0);
        int32_t *pr = (int32_t *)(arr + (ptrdiff_t)(n - 1) * (ptrdiff_t)stride);

        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)pairs);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t p = 0;
        for (; p + vlmax <= (size_t)pairs;
             p += vlmax,
             pl += (ptrdiff_t)vlmax * (ptrdiff_t)stride,
             pr -= (ptrdiff_t)vlmax * (ptrdiff_t)stride) {
            vint32m1_t lv = __riscv_vlse32_v_i32m1(pl, byte_stride, vlmax);
            vint32m1_t rv = __riscv_vlse32_v_i32m1(pr, byte_stride_neg, vlmax);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(lv, rv, vlmax);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vlmax);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdelta, vlmax);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdelta, vneg, mneg, vlmax);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vabs, cap, vlmax);

            vint32m1_t l_small = __riscv_vadd_vv_i32m1(lv, vabs, vlmax);
            vint32m1_t r_small = __riscv_vsub_vv_i32m1(rv, vabs, vlmax);
            vint32m1_t l_big = __riscv_vadd_vx_i32m1(lv, -cap, vlmax);
            vint32m1_t r_big = __riscv_vadd_vx_i32m1(rv, cap, vlmax);

            vint32m1_t nl = __riscv_vmerge_vvm_i32m1(l_small, l_big, mgt, vlmax);
            vint32m1_t nr = __riscv_vmerge_vvm_i32m1(r_small, r_big, mgt, vlmax);

            __riscv_vsse32_v_i32m1(pl, byte_stride, nl, vlmax);
            __riscv_vsse32_v_i32m1(pr, byte_stride_neg, nr, vlmax);

            vint64m2_t nl64 = __riscv_vsext_vf2_i64m2(nl, vlmax);
            vint64m2_t nr64 = __riscv_vsext_vf2_i64m2(nr, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vadd_vv_i64m2(nl64, nr64, vlmax), vlmax);
        }

        if (p < (size_t)pairs) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)pairs - p);
            vint32m1_t lv = __riscv_vlse32_v_i32m1(pl, byte_stride, vl);
            vint32m1_t rv = __riscv_vlse32_v_i32m1(pr, byte_stride_neg, vl);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(lv, rv, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdelta, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdelta, vneg, mneg, vl);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vabs, cap, vl);

            vint32m1_t l_small = __riscv_vadd_vv_i32m1(lv, vabs, vl);
            vint32m1_t r_small = __riscv_vsub_vv_i32m1(rv, vabs, vl);
            vint32m1_t l_big = __riscv_vadd_vx_i32m1(lv, -cap, vl);
            vint32m1_t r_big = __riscv_vadd_vx_i32m1(rv, cap, vl);

            vint32m1_t nl = __riscv_vmerge_vvm_i32m1(l_small, l_big, mgt, vl);
            vint32m1_t nr = __riscv_vmerge_vvm_i32m1(r_small, r_big, mgt, vl);

            __riscv_vsse32_v_i32m1(pl, byte_stride, nl, vl);
            __riscv_vsse32_v_i32m1(pr, byte_stride_neg, nr, vl);

            vint64m2_t nl64 = __riscv_vsext_vf2_i64m2(nl, vl);
            vint64m2_t nr64 = __riscv_vsext_vf2_i64m2(nr, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vadd_vv_i64m2(nl64, nr64, vl), vl);
        }

        reduced += (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax));
        (void)vzero32;
    }

    if ((n & 1) != 0) {
        reduced += (long long)arr[(n / 2) * stride];
    }

    return reduced;
}
