/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2097
 * Dataset record id: teacher::codenet_4b907982ce05df6f_variant_a::grounded_direct_v1
 * sample_id: codenet_4b907982ce05df6f_variant_a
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
int strided_threshold_reduce(const int *src, int n, int *dst, int m, int stride, int threshold, long long *sum_out)
{
    if (!src || !dst || n < 0 || m <= 0 || stride <= 0) {
        return -1;
    }

    long long sum = 0;
    int changed = 0;
    long long upper = (long long)threshold;
    long long lower = -upper;

    for (int i = 0, pos = 0; i < n; ++i, pos += stride) {
        if (pos >= m) {
            pos %= m;
        }

        long long x = (long long)src[i];
        if (x > upper) {
            dst[pos] += (int)(x - upper);
            changed++;
        } else if (x < lower) {
            dst[pos] += (int)(x - lower);
            changed++;
        } else {
            long long blended = (long long)dst[pos] * 3 + x;
            dst[pos] = (int)(blended / 4);
        }

        sum += dst[pos];
    }

    if (sum_out) {
        *sum_out = sum;
    }

    return changed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_threshold_reduce(const int *src, int n, int *dst, int m, int stride, int threshold, long long *sum_out)
{
    if (!src || !dst || n < 0 || m <= 0 || stride <= 0) {
        return -1;
    }

    long long sum = 0;
    int changed = 0;
    long long upper = (long long)threshold;
    long long lower = -upper;

    if (n > 0 && (long long)(n - 1) * (long long)stride < (long long)m) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vchg_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t vsrc32 = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            vint32m1_t vdst32 = __riscv_vlse32_v_i32m1((const int32_t *)(dst + i * stride), byte_stride, vl);

            vint64m2_t vsrc64 = __riscv_vsext_vf2_i64m2(vsrc32, vl);
            vint64m2_t vdst64 = __riscv_vsext_vf2_i64m2(vdst32, vl);

            vbool32_t m_hi = __riscv_vmsgt_vx_i64m2_b32(vsrc64, upper, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i64m2_b32(vsrc64, lower, vl);

            vint64m2_t vdst3 = __riscv_vmul_vx_i64m2(vdst64, 3, vl);
            vint64m2_t vblended = __riscv_vadd_vv_i64m2(vdst3, vsrc64, vl);
            vint64m2_t vout64 = __riscv_vdiv_vx_i64m2(vblended, 4, vl);

            vint64m2_t vhi = __riscv_vadd_vv_i64m2(vdst64, __riscv_vsub_vx_i64m2(vsrc64, upper, vl), vl);
            vint64m2_t vlo = __riscv_vadd_vv_i64m2(vdst64, __riscv_vsub_vx_i64m2(vsrc64, lower, vl), vl);

            vint64m2_t diff_hi = __riscv_vsub_vv_i64m2(vhi, vout64, vl);
            vout64 = __riscv_vadd_vv_i64m2_m(m_hi, vout64, diff_hi, vl);

            vint64m2_t diff_lo = __riscv_vsub_vv_i64m2(vlo, vout64, vl);
            vout64 = __riscv_vadd_vv_i64m2_m(m_lo, vout64, diff_lo, vl);

            vint32m1_t vout32 = __riscv_vnsra_wx_i32m1(vout64, 0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(dst + i * stride), byte_stride, vout32, vl);

            vchg_acc = __riscv_vadd_vx_i32m1_m(m_hi, vchg_acc, 1, vl);
            vchg_acc = __riscv_vadd_vx_i32m1_m(m_lo, vchg_acc, 1, vl);

            vint64m2_t vout32_64 = __riscv_vsext_vf2_i64m2(vout32, vl);
            vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vout32_64, vl);

            i += (int)vl;
        }

        (void)__riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vchg_red = __riscv_vredsum_vs_i32m1_i32m1(vchg_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        int32_t ctmp[1];
        __riscv_vse32_v_i32m1(ctmp, vchg_red, 1);
        changed = ctmp[0];

        (void)__riscv_vsetvl_e64m2(vlmax);
        vint64m1_t vsum_red = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        int64_t stmp[1];
        __riscv_vse64_v_i64m1(stmp, vsum_red, 1);
        sum = (long long)stmp[0];
    } else {
        for (int i = 0, pos = 0; i < n; ++i, pos += stride) {
            if (pos >= m) {
                pos %= m;
            }

            long long x = (long long)src[i];
            if (x > upper) {
                dst[pos] += (int)(x - upper);
                changed++;
            } else if (x < lower) {
                dst[pos] += (int)(x - lower);
                changed++;
            } else {
                long long blended = (long long)dst[pos] * 3 + x;
                dst[pos] = (int)(blended / 4);
            }

            sum += dst[pos];
        }
    }

    if (sum_out) {
        *sum_out = sum;
    }

    return changed;
}
