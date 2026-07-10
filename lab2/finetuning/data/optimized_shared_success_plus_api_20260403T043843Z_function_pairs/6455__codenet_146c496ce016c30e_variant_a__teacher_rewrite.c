/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6455
 * Dataset record id: teacher::codenet_146c496ce016c30e_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_146c496ce016c30e_variant_a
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
int update_strided_divisor_scores(const int *values, int *scores, int count, int stride, int cutoff) {
    int reduced = 0;
    if (count <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < count; ++i) {
        int idx = i * stride;
        int n = values[idx];
        if (n < 0) {
            n = -n;
        }
        if (n == 0) {
            scores[idx] = 0;
            continue;
        }

        int rest = n;
        int divisor_count = 1;
        for (int d = 2; d <= rest / d; ++d) {
            int exponent = 0;
            while (rest % d == 0) {
                rest /= d;
                ++exponent;
            }
            if (exponent > 0) {
                divisor_count *= (exponent + 1);
            }
        }
        if (rest > 1) {
            divisor_count *= 2;
        }

        if (divisor_count >= cutoff) {
            scores[idx] = divisor_count;
            reduced += divisor_count;
        } else {
            scores[idx] = -divisor_count;
            reduced -= divisor_count;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_divisor_scores(const int *values, int *scores, int count, int stride, int cutoff)
{
    if (count <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2((int64_t)0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int32_t *in_ptr = (const int32_t *)(values + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(in_ptr, byte_stride, vl);

        vint32m1_t sgn = __riscv_vsra_vx_i32m1(vvals, 31, vl);
        vint32m1_t ax = __riscv_vxor_vv_i32m1(vvals, sgn, vl);
        vint32m1_t abs32 = __riscv_vsub_vv_i32m1(ax, sgn, vl);

        vuint32m1_t rest = __riscv_vreinterpret_v_i32m1_u32m1(abs32);
        vbool32_t m_zero = __riscv_vmseq_vx_u32m1_b32(rest, 0u, vl);

        vuint32m1_t divcnt = __riscv_vmv_v_x_u32m1(1u, vl);
        divcnt = __riscv_vmerge_vxm_u32m1(divcnt, 0u, m_zero, vl);

        {
            vuint32m1_t vand1 = __riscv_vand_vx_u32m1(rest, 1u, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vand1, 0u, vl);
            vbool32_t m_div = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_zero, vl), m_even, vl);
            vuint32m1_t vexp = __riscv_vmv_v_x_u32m1(0u, vl);
            while (__riscv_vfirst_m_b32(m_div, vl) >= 0) {
                rest = __riscv_vdivu_vx_u32m1_m(m_div, rest, 2u, vl);
                vexp = __riscv_vadd_vx_u32m1_m(m_div, vexp, 1u, vl);
                vand1 = __riscv_vand_vx_u32m1(rest, 1u, vl);
                m_even = __riscv_vmseq_vx_u32m1_b32(vand1, 0u, vl);
                m_div = __riscv_vmand_mm_b32(m_div, m_even, vl);
            }

            vbool32_t m_exp = __riscv_vmsne_vx_u32m1_b32(vexp, 0u, vl);
            vuint32m1_t factor = __riscv_vadd_vx_u32m1(vexp, 1u, vl);
            divcnt = __riscv_vmul_vv_u32m1_m(m_exp, divcnt, factor, vl);
        }

        for (uint32_t d = 3;; d += 2) {
            uint32_t d2 = d * d;
            vbool32_t m_need = __riscv_vmsgeu_vx_u32m1_b32(rest, d2, vl);
            if (__riscv_vfirst_m_b32(m_need, vl) < 0) {
                break;
            }

            vuint32m1_t rem = __riscv_vremu_vx_u32m1(rest, d, vl);
            vbool32_t m_div = __riscv_vmseq_vx_u32m1_b32(rem, 0u, vl);
            m_div = __riscv_vmand_mm_b32(m_need, m_div, vl);
            if (__riscv_vfirst_m_b32(m_div, vl) < 0) {
                continue;
            }

            vuint32m1_t vexp = __riscv_vmv_v_x_u32m1(0u, vl);
            while (__riscv_vfirst_m_b32(m_div, vl) >= 0) {
                rest = __riscv_vdivu_vx_u32m1_m(m_div, rest, d, vl);
                vexp = __riscv_vadd_vx_u32m1_m(m_div, vexp, 1u, vl);
                rem = __riscv_vremu_vx_u32m1(rest, d, vl);
                vbool32_t m_rem0 = __riscv_vmseq_vx_u32m1_b32(rem, 0u, vl);
                m_div = __riscv_vmand_mm_b32(m_div, m_rem0, vl);
            }

            vbool32_t m_exp = __riscv_vmsne_vx_u32m1_b32(vexp, 0u, vl);
            vuint32m1_t factor = __riscv_vadd_vx_u32m1(vexp, 1u, vl);
            divcnt = __riscv_vmul_vv_u32m1_m(m_exp, divcnt, factor, vl);
        }

        {
            vbool32_t m_rest = __riscv_vmsgtu_vx_u32m1_b32(rest, 1u, vl);
            vuint32m1_t vtwo = __riscv_vmv_v_x_u32m1(2u, vl);
            divcnt = __riscv_vmul_vv_u32m1_m(m_rest, divcnt, vtwo, vl);
        }

        vint32m1_t div_i32 = __riscv_vreinterpret_v_u32m1_i32m1(divcnt);
        vbool32_t m_keep = __riscv_vmsge_vx_i32m1_b32(div_i32, cutoff, vl);
        vint32m1_t neg_i32 = __riscv_vneg_v_i32m1(div_i32, vl);
        vint32m1_t vscore = __riscv_vmerge_vvm_i32m1(neg_i32, div_i32, m_keep, vl);

        int32_t *out_ptr = (int32_t *)(scores + (ptrdiff_t)i * (ptrdiff_t)stride);
        __riscv_vsse32_v_i32m1(out_ptr, byte_stride, vscore, vl);

        vint64m2_t vscore64 = __riscv_vwadd_vx_i64m2(vscore, 0, vl);
        vint64m2_t vacc_new = __riscv_vadd_vv_i64m2(vacc, vscore64, vl);
        if (vl == vlmax) {
            vacc = vacc_new;
        } else {
            vbool32_t m_upd = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vlmax);
            vacc = __riscv_vmerge_vvm_i64m2(vacc, vacc_new, m_upd, vlmax);
        }

        i += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    return (int)__riscv_vmv_x_s_i64m1_i64(vsum);
}
