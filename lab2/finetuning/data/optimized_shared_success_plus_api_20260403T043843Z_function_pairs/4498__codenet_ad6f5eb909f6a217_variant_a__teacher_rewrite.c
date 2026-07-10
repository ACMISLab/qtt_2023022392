/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4498
 * Dataset record id: teacher::codenet_ad6f5eb909f6a217_variant_a::grounded_direct_v1
 * sample_id: codenet_ad6f5eb909f6a217_variant_a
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
int stride_conditional_ratio(const int *src, int n, int stride, int pivot, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long numerator = 1;
    long long denominator = 1;
    long long reduction = 0;

    for (int i = 0; i < n; ++i) {
        int left = (i > 0) ? src[i - 1] : src[i];
        int right = (i + 1 < n) ? src[i + 1] : src[i];
        long long mixed = (long long)src[i] + (long long)left - (long long)right;
        if (mixed > 2147483647LL) mixed = 2147483647LL;
        if (mixed < -2147483648LL) mixed = -2147483648LL;
        dst[i] = (int)mixed;
    }

    for (int i = 0; i < n; i += stride) {
        long long delta = (long long)dst[i] - (long long)pivot;
        if (delta >= 0) {
            long long factor = delta + 1LL;
            if (factor != 0 && numerator <= 9223372036854775807LL / factor) {
                numerator *= factor;
            } else {
                numerator = 9223372036854775807LL;
            }
            reduction += delta;
        } else {
            long long factor = -delta + 1LL;
            if (factor != 0 && denominator <= 9223372036854775807LL / factor) {
                denominator *= factor;
            } else {
                denominator = 9223372036854775807LL;
            }
            reduction -= delta;
        }
    }

    long long score = numerator / denominator + reduction;
    if (score > 2147483647LL) score = 2147483647LL;
    if (score < -2147483648LL) score = -2147483648LL;
    return (int)score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_ratio(const int *src, int n, int stride, int pivot, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long numerator = 1;
    long long denominator = 1;
    long long reduction = 0;

    if (n == 1) {
        dst[0] = src[0];
    } else {
        {
            long long mixed0 = (long long)src[0] + (long long)src[0] - (long long)src[1];
            if (mixed0 > 2147483647LL) mixed0 = 2147483647LL;
            if (mixed0 < -2147483648LL) mixed0 = -2147483648LL;
            dst[0] = (int)mixed0;
        }

        int remaining = n - 2;
        const int *p_left = src;
        const int *p_cur = src + 1;
        const int *p_right = src + 2;
        int *p_dst = dst + 1;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)p_left, vl);
            vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)p_cur, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)p_right, vl);

            vint64m2_t vleft64 = __riscv_vsext_vf2_i64m2(vleft, vl);
            vint64m2_t vcur64 = __riscv_vsext_vf2_i64m2(vcur, vl);
            vint64m2_t vright64 = __riscv_vsext_vf2_i64m2(vright, vl);

            vint64m2_t vmixed = __riscv_vadd_vv_i64m2(vcur64, vleft64, vl);
            vmixed = __riscv_vsub_vv_i64m2(vmixed, vright64, vl);

            vmixed = __riscv_vmin_vx_i64m2(vmixed, 2147483647LL, vl);
            vmixed = __riscv_vmax_vx_i64m2(vmixed, (-2147483647LL - 1LL), vl);

            vint32m1_t vout = __riscv_vnsra_wx_i32m1(vmixed, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)p_dst, vout, vl);

            p_left += (ptrdiff_t)vl;
            p_cur += (ptrdiff_t)vl;
            p_right += (ptrdiff_t)vl;
            p_dst += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }

        {
            long long mixedn = (long long)src[n - 1] + (long long)src[n - 2] - (long long)src[n - 1];
            if (mixedn > 2147483647LL) mixedn = 2147483647LL;
            if (mixedn < -2147483648LL) mixedn = -2147483648LL;
            dst[n - 1] = (int)mixedn;
        }
    }

    for (int i = 0; i < n; i += stride) {
        long long delta = (long long)dst[i] - (long long)pivot;
        if (delta >= 0) {
            long long factor = delta + 1LL;
            if (factor != 0 && numerator <= 9223372036854775807LL / factor) {
                numerator *= factor;
            } else {
                numerator = 9223372036854775807LL;
            }
            reduction += delta;
        } else {
            long long factor = -delta + 1LL;
            if (factor != 0 && denominator <= 9223372036854775807LL / factor) {
                denominator *= factor;
            } else {
                denominator = 9223372036854775807LL;
            }
            reduction -= delta;
        }
    }

    long long score = numerator / denominator + reduction;
    if (score > 2147483647LL) score = 2147483647LL;
    if (score < -2147483648LL) score = -2147483648LL;
    return (int)score;
}
