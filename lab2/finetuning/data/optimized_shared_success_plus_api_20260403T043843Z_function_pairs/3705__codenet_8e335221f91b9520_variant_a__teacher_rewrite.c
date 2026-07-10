/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3705
 * Dataset record id: teacher::codenet_8e335221f91b9520_variant_a::grounded_direct_v1
 * sample_id: codenet_8e335221f91b9520_variant_a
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
long long smooth_gap_reduce(const int *input, int *buffer, int length, int stride, int shrink, int limit)
{
    if (input == 0 || buffer == 0 || length <= 0 || stride <= 0 || shrink <= 1 || limit < 0)
        return 0;

    int p = 0;
    while (p < length) {
        buffer[p * stride] = input[p * stride];
        p++;
    }

    int gap = length;
    while (gap > 1) {
        gap /= shrink;
        if (gap < 1)
            gap = 1;

        int i = 0;
        while (i + gap < length) {
            int a_idx = i * stride;
            int b_idx = (i + gap) * stride;
            int a = buffer[a_idx];
            int b = buffer[b_idx];
            int diff = b - a;

            if (diff > limit) {
                int adjust = (diff - limit) / 2;
                buffer[a_idx] = a + adjust;
                buffer[b_idx] = b - adjust;
            } else if (diff < -limit) {
                int adjust = (-limit - diff) / 2;
                buffer[a_idx] = a - adjust;
                buffer[b_idx] = b + adjust;
            } else {
                buffer[a_idx] = (2 * a + b) / 3;
            }

            i++;
        }
    }

    long long total = 0;
    int k = 0;
    while (k < length) {
        int v = buffer[k * stride];
        total += (v < 0) ? -(long long)v : (long long)v;
        k++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long smooth_gap_reduce(const int *input, int *buffer, int length, int stride, int shrink, int limit)
{
    if (input == 0 || buffer == 0 || length <= 0 || stride <= 0 || shrink <= 1 || limit < 0)
        return 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int p = 0;
    while (p < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - p));
        vint32m1_t vin = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)p * (ptrdiff_t)stride, byte_stride, vl);
        __riscv_vsse32_v_i32m1(buffer + (ptrdiff_t)p * (ptrdiff_t)stride, byte_stride, vin, vl);
        p += (int)vl;
    }

    int gap = length;
    while (gap > 1) {
        gap /= shrink;
        if (gap < 1)
            gap = 1;

        int i = 0;
        while (i + gap < length) {
            int remain = length - gap - i;
            int max_chunk = gap / 2;

            if (max_chunk > 0 && remain > 0) {
                int avl_i = remain < max_chunk ? remain : max_chunk;
                size_t vl = __riscv_vsetvl_e32m1((size_t)avl_i);

                if (vl > 0) {
                    vint32m1_t va = __riscv_vlse32_v_i32m1(buffer + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
                    vint32m1_t vb = __riscv_vlse32_v_i32m1(buffer + (ptrdiff_t)(i + gap) * (ptrdiff_t)stride, byte_stride, vl);
                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vb, va, vl);
                    vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vdiff, limit, vl);
                    vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdiff, -limit, vl);

                    vint32m1_t v2a = __riscv_vadd_vv_i32m1(va, va, vl);
                    vint32m1_t vnum = __riscv_vadd_vv_i32m1(v2a, vb, vl);

                    vint32m1_t va_new = __riscv_vdiv_vx_i32m1(vnum, 3, vl);
                    vint32m1_t vb_new = vb;

                    vint32m1_t tmp_gt = __riscv_vsub_vx_i32m1(vdiff, limit, vl);
                    vint32m1_t adj_gt = __riscv_vsra_vx_i32m1(tmp_gt, 1, vl);
                    vint32m1_t a_gt = __riscv_vadd_vv_i32m1(va, adj_gt, vl);
                    vint32m1_t b_gt = __riscv_vsub_vv_i32m1(vb, adj_gt, vl);
                    va_new = __riscv_vmerge_vvm_i32m1(va_new, a_gt, m_gt, vl);
                    vb_new = __riscv_vmerge_vvm_i32m1(vb_new, b_gt, m_gt, vl);

                    vint32m1_t tmp_lt = __riscv_vrsub_vx_i32m1(vdiff, -limit, vl);
                    vint32m1_t adj_lt = __riscv_vsra_vx_i32m1(tmp_lt, 1, vl);
                    vint32m1_t a_lt = __riscv_vsub_vv_i32m1(va, adj_lt, vl);
                    vint32m1_t b_lt = __riscv_vadd_vv_i32m1(vb, adj_lt, vl);
                    va_new = __riscv_vmerge_vvm_i32m1(va_new, a_lt, m_lt, vl);
                    vb_new = __riscv_vmerge_vvm_i32m1(vb_new, b_lt, m_lt, vl);

                    __riscv_vsse32_v_i32m1(buffer + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, va_new, vl);
                    __riscv_vsse32_v_i32m1(buffer + (ptrdiff_t)(i + gap) * (ptrdiff_t)stride, byte_stride, vb_new, vl);

                    i += (int)vl;
                    continue;
                }
            }

            {
                int a_idx = i * stride;
                int b_idx = (i + gap) * stride;
                int a = buffer[a_idx];
                int b = buffer[b_idx];
                int diff = b - a;

                if (diff > limit) {
                    int adjust = (diff - limit) / 2;
                    buffer[a_idx] = a + adjust;
                    buffer[b_idx] = b - adjust;
                } else if (diff < -limit) {
                    int adjust = (-limit - diff) / 2;
                    buffer[a_idx] = a - adjust;
                    buffer[b_idx] = b + adjust;
                } else {
                    buffer[a_idx] = (2 * a + b) / 3;
                }

                i++;
            }
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < length; k += (int)vlmax) {
        size_t remaining = (size_t)(length - k);
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const int32_t *base = (const int32_t *)(buffer + (ptrdiff_t)k * (ptrdiff_t)stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(active, base, byte_stride, vlmax);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, __riscv_vsub_vv_i32m1(vzero32, v, vlmax), mneg, vlmax);
        vabs = __riscv_vmerge_vvm_i32m1(vzero32, vabs, active, vlmax);

        vint64m2_t vwide = __riscv_vwadd_vx_i64m2(vabs, 0, vlmax);
        vacc64 = __riscv_vadd_vv_i64m2(vacc64, vwide, vlmax);
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    (void)__riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vzero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(red);
}
