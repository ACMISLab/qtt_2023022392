/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4713
 * Dataset record id: teacher::codenet_b6bab79faa5f45a8_variant_a::grounded_direct_v1
 * sample_id: codenet_b6bab79faa5f45a8_variant_a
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
int reduce_strided_prefix_with_tail_skip(const int *src, int *dst, int len, int stride, int n, int threshold) {
    int logical_len = 0;
    int pos = 0;
    int i = 0;
    int keep;
    int acc = 0;

    if (src == 0 || dst == 0 || len <= 0 || stride <= 0) {
        return 0;
    }
    if (n < 0) {
        n = 0;
    }
    if (threshold < 0) {
        threshold = 0;
    }

    while (pos < len) {
        logical_len++;
        pos += stride;
    }

    keep = logical_len - n;
    if (keep < 0) {
        keep = 0;
    }

    pos = 0;
    i = 0;
    while (pos < len && i < keep) {
        int v = src[pos];

        if (v > threshold) {
            v = threshold + (v - threshold) / 2;
        } else if (v < -threshold) {
            v = -threshold + (v + threshold) / 2;
        } else if ((i % 3) == 2) {
            v += i;
        }

        dst[i] = v;

        if (v >= 0) {
            acc += v;
        } else {
            acc -= (-v) / 2;
        }

        pos += stride;
        i++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_prefix_with_tail_skip(const int *src, int *dst, int len, int stride, int n, int threshold)
{
    int logical_len = 0;
    int pos = 0;
    int keep;

    if (src == 0 || dst == 0 || len <= 0 || stride <= 0) {
        return 0;
    }
    if (n < 0) {
        n = 0;
    }
    if (threshold < 0) {
        threshold = 0;
    }

    while (pos < len) {
        logical_len++;
        pos += stride;
    }

    keep = logical_len - n;
    if (keep < 0) {
        keep = 0;
    }

    if (keep == 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int neg_threshold = -threshold;

    size_t vl = __riscv_vsetvl_e32m1((size_t)keep);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    for (int i = 0; i < keep; i += (int)vl) {
        int rem = keep - i;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vl);

        vint32m1_t v =
            __riscv_vlse32_v_i32m1_m(m_active, src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v, neg_threshold, vl);

        vint32m1_t v_high = __riscv_vsub_vx_i32m1(v, threshold, vl);
        v_high = __riscv_vsra_vx_i32m1(v_high, 1, vl);
        v_high = __riscv_vadd_vx_i32m1(v_high, threshold, vl);

        vint32m1_t v_low = __riscv_vadd_vx_i32m1(v, threshold, vl);
        {
            vint32m1_t shifted = __riscv_vsra_vx_i32m1(v_low, 1, vl);
            vint32m1_t lsb = __riscv_vand_vx_i32m1(v_low, 1, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_low, 0, vl);
            vint32m1_t corr = __riscv_vmerge_vvm_i32m1(vzero, lsb, m_neg, vl);
            v_low = __riscv_vadd_vv_i32m1(shifted, corr, vl);
        }
        v_low = __riscv_vadd_vx_i32m1(v_low, neg_threshold, vl);

        vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v, v_high, m_gt, vl);
        v_out = __riscv_vmerge_vvm_i32m1(v_out, v_low, m_lt, vl);

        vbool32_t m_le_th = __riscv_vmsle_vx_i32m1_b32(v, threshold, vl);
        vbool32_t m_ge_negth = __riscv_vmsge_vx_i32m1_b32(v, neg_threshold, vl);
        vbool32_t m_mid = __riscv_vmand_mm_b32(m_le_th, m_ge_negth, vl);

        vuint32m1_t idx_u = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vuint32m1_t q = __riscv_vmulhu_vx_u32m1(idx_u, 0xAAAAAAABu, vl);
        q = __riscv_vsrl_vx_u32m1(q, 1, vl);
        vuint32m1_t mod = __riscv_vsub_vv_u32m1(idx_u, __riscv_vmul_vx_u32m1(q, 3u, vl), vl);
        vbool32_t m_mod2 = __riscv_vmseq_vx_u32m1_b32(mod, 2u, vl);
        vbool32_t m_add = __riscv_vmand_mm_b32(m_mid, m_mod2, vl);

        vint32m1_t v_idx = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);
        vint32m1_t v_out_plus = __riscv_vadd_vv_i32m1(v_out, v_idx, vl);
        v_out = __riscv_vmerge_vvm_i32m1(v_out, v_out_plus, m_add, vl);

        __riscv_vse32_v_i32m1_m(m_active, dst + i, v_out, vl);

        vbool32_t m_vneg = __riscv_vmslt_vx_i32m1_b32(v_out, 0, vl);
        vint32m1_t v_abs = __riscv_vneg_v_i32m1(v_out, vl);
        vint32m1_t v_half = __riscv_vsra_vx_i32m1(v_abs, 1, vl);
        vint32m1_t v_contrib_neg = __riscv_vneg_v_i32m1(v_half, vl);
        vint32m1_t v_contrib = __riscv_vmerge_vvm_i32m1(v_out, v_contrib_neg, m_vneg, vl);
        v_contrib = __riscv_vmerge_vvm_i32m1(vzero, v_contrib, m_active, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v_contrib, vl);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
