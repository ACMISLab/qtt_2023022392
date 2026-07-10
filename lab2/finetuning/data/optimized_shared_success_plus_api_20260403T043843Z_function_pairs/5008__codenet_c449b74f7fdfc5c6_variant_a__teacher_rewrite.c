/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5008
 * Dataset record id: teacher::codenet_c449b74f7fdfc5c6_variant_a::grounded_direct_v1
 * sample_id: codenet_c449b74f7fdfc5c6_variant_a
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
int strided_conditional_prefix_min(const int *src, int *prefix, int n, int stride, int threshold)
{
    if (src == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int rolling = 0;
    for (int i = 0; i < n; ++i) {
        int x = src[i * stride];
        int prev = (i == 0) ? 0 : prefix[i - 1];

        if (x > threshold) {
            prefix[i] = prev + (x - threshold);
        } else if (x < -threshold) {
            prefix[i] = prev - (-threshold - x);
        } else {
            prefix[i] = prev + x;
        }

        if ((i & 1) == 0 && prefix[i] > prev) {
            prefix[i] -= 1;
        }

        rolling += prefix[i];
    }

    int min_value = prefix[0];
    for (int j = 1; j < n; ++j) {
        if (prefix[j] < min_value) {
            min_value = prefix[j];
        }
    }

    return min_value + rolling;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_conditional_prefix_min(const int *src, int *prefix, int n, int stride, int threshold)
{
    if (src == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int carry = 0;
    size_t vlmax_used = 0;
    vint32m1_t vsum;
    vint32m1_t vminv;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vx, -threshold, vl);

        vint32m1_t v_gt_val = __riscv_vsub_vx_i32m1(vx, threshold, vl);
        vint32m1_t v_lt_val = __riscv_vadd_vx_i32m1(vx, threshold, vl);

        vint32m1_t v_not_gt = __riscv_vmerge_vvm_i32m1(vx, v_lt_val, m_lt, vl);
        vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(v_not_gt, v_gt_val, m_gt, vl);

        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vadd, 0, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
        vbool32_t m_sub1 = __riscv_vmand_mm_b32(m_even, m_pos, vl);

        vint32m1_t vaddm1 = __riscv_vsub_vx_i32m1(vadd, 1, vl);
        vint32m1_t va = __riscv_vmerge_vvm_i32m1(vadd, vaddm1, m_sub1, vl);

        if (vlmax_used == 0) {
            vlmax_used = vl;
            vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vminv = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
        }

        vint32m1_t vscan = va;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t vsh = __riscv_vslideup_vx_i32m1(vzero, vscan, offset, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vsh, vl);
        }

        vint32m1_t vprefix = __riscv_vadd_vx_i32m1(vscan, carry, vl);
        __riscv_vse32_v_i32m1(prefix + i, vprefix, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vprefix, vl);
        vminv = __riscv_vmin_vv_i32m1(vminv, vprefix, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vprefix, (size_t)(vl - 1), vl);
        carry = __riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
    }

    size_t vlr = __riscv_vsetvl_e32m1(vlmax_used);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlr);
    vint32m1_t vs = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlr);
    int rolling = __riscv_vmv_x_s_i32m1_i32(vs);

    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0x7fffffff, vlr);
    vint32m1_t vm = __riscv_vredmin_vs_i32m1_i32m1(vminv, vmax, vlr);
    int min_value = __riscv_vmv_x_s_i32m1_i32(vm);

    return min_value + rolling;
}
