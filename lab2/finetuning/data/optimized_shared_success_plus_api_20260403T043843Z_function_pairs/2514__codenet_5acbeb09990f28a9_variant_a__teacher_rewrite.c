/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2514
 * Dataset record id: teacher::codenet_5acbeb09990f28a9_variant_a::grounded_direct_v1
 * sample_id: codenet_5acbeb09990f28a9_variant_a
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
int build_strided_score(const int *input, int n, int stride, int penalty, int *dp) {
    if (input == 0 || dp == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        dp[i] = 0;
    }

    int best = 0;
    for (int i = 0; i < n; ++i) {
        int x = *(input + i);
        int score = x - penalty;

        if ((i % 2) == 0 && x > 0) {
            score += x / 3;
        } else if (x < 0) {
            score -= (-x) / 2;
        }

        int carry = 0;
        int prev = i - stride;
        if (prev >= 0 && dp[prev] > 0) {
            carry = dp[prev];
        }

        dp[i] = score + carry;

        if (i + stride < n && dp[i] > 0) {
            dp[i] += (input[i + stride] > x) ? 1 : -1;
        }

        if (i == 0 || dp[i] > best) {
            best = dp[i];
        }
    }

    int reduction = 0;
    for (int i = 0; i < n; i += stride) {
        if (dp[i] > 0) {
            reduction += dp[i];
        }
    }

    return best + reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_strided_score(const int *input, int n, int stride, int penalty, int *dp)
{
    if (input == 0 || dp == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + i, vz, vl);
        i += (int)vl;
    }

    int best = 0;
    for (int i = 0; i < n; ++i) {
        int x = input[i];
        int score = x - penalty;
        if ((i & 1) == 0 && x > 0) {
            score += x / 3;
        } else if (x < 0) {
            score -= (-x) / 2;
        }
        int carry = 0;
        int prev = i - stride;
        if (prev >= 0 && dp[prev] > 0) {
            carry = dp[prev];
        }

        int value = score + carry;
        if (i + stride < n && value > 0) {
            value += (input[i + stride] > x) ? 1 : -1;
        }

        dp[i] = value;
        if (i == 0 || value > best) {
            best = value;
        }
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlacc = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlacc);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *base = dp + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t vd = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vd, 0, vl);
        vint32m1_t vpos = __riscv_vmerge_vxm_i32m1(vd, 0, mpos, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vpos, vl);
        k += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlacc);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlacc);
    int reduction = __riscv_vmv_x_s_i32m1_i32(vsum);

    return best + reduction;
}
