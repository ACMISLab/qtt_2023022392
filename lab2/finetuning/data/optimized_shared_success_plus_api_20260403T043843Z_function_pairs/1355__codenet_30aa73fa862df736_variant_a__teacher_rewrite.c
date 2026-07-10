/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1355
 * Dataset record id: teacher::codenet_30aa73fa862df736_variant_a::grounded_direct_v1
 * sample_id: codenet_30aa73fa862df736_variant_a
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
int stride_signed_digit_filter(const int *src, int n, int stride, int threshold, int *dst) {
    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    const int *read_ptr = src;
    int *write_ptr = dst;
    int i = 0;
    int reduction = 0;

    while (i < n) {
        int x = read_ptr[0];
        long long mag = (long long)x;
        int digits[20];
        int top = 0;
        int score = 0;

        if (mag < 0) {
            mag = -mag;
        }

        if (mag == 0) {
            digits[top++] = 0;
        }

        while (mag > 0) {
            digits[top++] = (int)(mag % 10);
            mag /= 10;
        }

        while (top > 0) {
            int d = digits[--top];
            if ((d & 1) == 0) {
                score -= d;
            } else {
                score += d;
            }
        }

        if (x < 0) {
            score = -score;
        }

        if (score > threshold) {
            write_ptr[0] = score - threshold;
        } else if (score < -threshold) {
            write_ptr[0] = score + threshold;
        } else {
            write_ptr[0] = 0;
        }

        reduction += write_ptr[0];
        read_ptr += stride;
        write_ptr += 1;
        i++;
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_signed_digit_filter(const int *src, int n, int stride, int threshold, int *dst)
{
    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const int32_t *read_ptr = (const int32_t *)(const void *)src;
    int32_t *write_ptr = (int32_t *)(void *)dst;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int remaining = n;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        const vint32m1_t vx = __riscv_vlse32_v_i32m1(read_ptr, byte_stride, vl);
        const vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);

        const vuint32m1_t u = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        const vuint32m1_t mag_neg = __riscv_vrsub_vx_u32m1(u, 0u, vl);
        vuint32m1_t mag = __riscv_vmerge_vvm_u32m1(u, mag_neg, neg, vl);

        vint32m1_t score = __riscv_vmv_v_x_i32m1(0, vl);
        for (int it = 0; it < 10; ++it) {
            const vuint32m1_t digit_u = __riscv_vremu_vx_u32m1(mag, 10u, vl);
            const vuint32m1_t oddbit = __riscv_vand_vx_u32m1(digit_u, 1u, vl);
            const vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(oddbit, 0u, vl);

            const vint32m1_t digit = __riscv_vreinterpret_v_u32m1_i32m1(digit_u);
            const vint32m1_t ndigit = __riscv_vneg_v_i32m1(digit, vl);
            const vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(ndigit, digit, modd, vl);
            score = __riscv_vadd_vv_i32m1(score, contrib, vl);

            mag = __riscv_vdivu_vx_u32m1(mag, 10u, vl);
        }

        const vint32m1_t score_neg = __riscv_vneg_v_i32m1(score, vl);
        score = __riscv_vmerge_vvm_i32m1(score, score_neg, neg, vl);

        vint32m1_t out = __riscv_vmv_v_x_i32m1(0, vl);
        const vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(score, threshold, vl);
        const vint32m1_t out_gt = __riscv_vsub_vx_i32m1(score, threshold, vl);
        out = __riscv_vmerge_vvm_i32m1(out, out_gt, mgt, vl);

        const vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(score, -threshold, vl);
        const vbool32_t mlt_only = __riscv_vmand_mm_b32(mlt, __riscv_vmnot_m_b32(mgt, vl), vl);
        const vint32m1_t out_lt = __riscv_vadd_vx_i32m1(score, threshold, vl);
        out = __riscv_vmerge_vvm_i32m1(out, out_lt, mlt_only, vl);

        __riscv_vse32_v_i32m1(write_ptr, out, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, out, vl);

        read_ptr += (ptrdiff_t)stride * (ptrdiff_t)vl;
        write_ptr += (ptrdiff_t)vl;
        remaining -= (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vres);
}
