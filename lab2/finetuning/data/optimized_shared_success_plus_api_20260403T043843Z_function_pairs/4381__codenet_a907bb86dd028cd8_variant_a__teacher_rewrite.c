/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4381
 * Dataset record id: teacher::codenet_a907bb86dd028cd8_variant_a::grounded_direct_v1
 * sample_id: codenet_a907bb86dd028cd8_variant_a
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
long long mirror_stride_blend(int *data, int n, int stride, int threshold) {
    if (!data || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    long long score = 0;
    int half = n / 2;
    for (int i = 0; i < half; i += stride) {
        int j = n - 1 - i;
        int left = data[i];
        int right = data[j];

        if (left - right > threshold) {
            data[i] = left - threshold;
            data[j] = right + threshold;
        } else if (right - left > threshold) {
            data[i] = left + threshold;
            data[j] = right - threshold;
        } else {
            data[i] = right;
            data[j] = left;
        }

        score += (long long)(data[i] - data[j]) * (i + 1);
    }

    if ((n & 1) != 0) {
        int c = n / 2;
        if (data[c] < 0) data[c] = -data[c];
        score += data[c];
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long mirror_stride_blend(int *data, int n, int stride, int threshold)
{
    if (!data || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    long long score = 0;
    int half = n / 2;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    if (half > 0) {
        int total_pairs = (half + stride - 1) / stride;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)total_pairs);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int i = 0; i < half; ) {
            int remaining = half - i;
            int remaining_pairs = (remaining + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_pairs);

            const int *left_base = data + i;
            const int *right_base = data + (n - 1 - i);

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_base, byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(right_base, -byte_stride, vl);

            vint32m1_t vdiff_lr = __riscv_vsub_vv_i32m1(vleft, vright, vl);
            vint32m1_t vdiff_rl = __riscv_vsub_vv_i32m1(vright, vleft, vl);

            vbool32_t m_lr = __riscv_vmsgt_vx_i32m1_b32(vdiff_lr, threshold, vl);
            vbool32_t m_rl = __riscv_vmsgt_vx_i32m1_b32(vdiff_rl, threshold, vl);

            vint32m1_t vleft_lr = __riscv_vsub_vx_i32m1(vleft, threshold, vl);
            vint32m1_t vright_lr = __riscv_vadd_vx_i32m1(vright, threshold, vl);

            vint32m1_t vleft_rl = __riscv_vadd_vx_i32m1(vleft, threshold, vl);
            vint32m1_t vright_rl = __riscv_vsub_vx_i32m1(vright, threshold, vl);

            vint32m1_t vnew_left = __riscv_vmerge_vvm_i32m1(vright, vleft_rl, m_rl, vl);
            vnew_left = __riscv_vmerge_vvm_i32m1(vnew_left, vleft_lr, m_lr, vl);

            vint32m1_t vnew_right = __riscv_vmerge_vvm_i32m1(vleft, vright_rl, m_rl, vl);
            vnew_right = __riscv_vmerge_vvm_i32m1(vnew_right, vright_lr, m_lr, vl);

            __riscv_vsse32_v_i32m1(data + i, byte_stride, vnew_left, vl);
            __riscv_vsse32_v_i32m1(data + (n - 1 - i), -byte_stride, vnew_right, vl);

            vint32m1_t vdiff_new = __riscv_vsub_vv_i32m1(vnew_left, vnew_right, vl);

            vuint32m1_t vweight_u = __riscv_vadd_vx_u32m1(voff, (uint32_t)(i + 1), vl);
            vint32m1_t vweight = __riscv_vreinterpret_v_u32m1_i32m1(vweight_u);

            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vdiff_new, vweight, vl);
            vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vprod, vl);

            i += (int)vl * stride;
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t total = 0;
        __riscv_vse64_v_i64m1(&total, vred, 1);
        score = (long long)total;
    }

    if ((n & 1) != 0) {
        int c = n / 2;
        if (data[c] < 0) data[c] = -data[c];
        score += data[c];
    }

    return score;
}
