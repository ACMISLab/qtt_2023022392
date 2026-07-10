/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6473
 * Dataset record id: teacher::codenet_169da3e2624959da_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_169da3e2624959da_variant_a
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
int stride_hist_mismatch_score(const unsigned char *a, const unsigned char *b, int n, int step, int bias, int *peak_letter) {
    int cnt_a[26];
    int cnt_b[26];
    int i;
    int k;
    int score = 0;
    int max_idx = 0;
    int max_total = -1;

    if (peak_letter) {
        *peak_letter = -1;
    }
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    for (k = 0; k < 26; ++k) {
        cnt_a[k] = 0;
        cnt_b[k] = 0;
    }

    for (i = 0; i < n; i += step) {
        unsigned char ca = *(a + i);
        unsigned char cb = *(b + (n - 1 - i));

        if (ca >= (unsigned char)'a' && ca <= (unsigned char)'z') {
            int ia = (int)(ca - (unsigned char)'a');
            cnt_a[ia] += 1;
            score += (ia & 1) ? 1 : 2;
        } else if (ca >= (unsigned char)'A' && ca <= (unsigned char)'Z') {
            int ia = (int)(ca - (unsigned char)'A');
            cnt_a[ia] += 1;
            score += 1;
        } else {
            score -= bias;
        }

        if (cb >= (unsigned char)'a' && cb <= (unsigned char)'z') {
            int ib = (int)(cb - (unsigned char)'a');
            cnt_b[ib] += 1;
            score -= (ib % 3 == 0) ? bias : 1;
        } else if (cb >= (unsigned char)'A' && cb <= (unsigned char)'Z') {
            int ib = (int)(cb - (unsigned char)'A');
            cnt_b[ib] += 1;
            score -= 1;
        } else {
            score += bias;
        }

        if (ca == cb) {
            score += bias;
        }
    }

    for (k = 0; k < 26; ++k) {
        int diff = cnt_a[k] - cnt_b[k];
        int total = cnt_a[k] + cnt_b[k];

        if (diff < 0) {
            diff = -diff;
        }
        score += diff * (k + 1);

        if (total > max_total) {
            max_total = total;
            max_idx = k;
        }
    }

    if (peak_letter) {
        *peak_letter = max_idx;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_hist_mismatch_score(const unsigned char *a, const unsigned char *b, int n, int step, int bias, int *peak_letter)
{
    int cnt_a[26] = {0};
    int cnt_b[26] = {0};
    int max_idx = 0;
    int max_total = -1;

    if (peak_letter) {
        *peak_letter = -1;
    }
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }
    if (step <= 0) {
        step = 1;
    }

    long long total_elems_ll = ((long long)n + (long long)step - 1LL) / (long long)step;
    size_t vlmax = __riscv_vsetvl_e8m1((size_t)total_elems_ll);
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    int i = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)step;
    while (i < n) {
        int remaining = n - i;
        int avl = (remaining + step - 1) / step;
        size_t vl = __riscv_vsetvl_e8m1((size_t)avl);

        const unsigned char *pa = a + i;
        const unsigned char *pb = b + (n - 1 - i);
        vuint8m1_t va = __riscv_vlse8_v_u8m1(pa, byte_stride, vl);
        vuint8m1_t vb = __riscv_vlse8_v_u8m1(pb, -byte_stride, vl);

        vbool8_t m_a_upper = __riscv_vmand_mm_b8(
            __riscv_vmsgeu_vx_u8m1_b8(va, (uint8_t)'A', vl),
            __riscv_vmsleu_vx_u8m1_b8(va, (uint8_t)'Z', vl), vl);
        vbool8_t m_a_lower = __riscv_vmand_mm_b8(
            __riscv_vmsgeu_vx_u8m1_b8(va, (uint8_t)'a', vl),
            __riscv_vmsleu_vx_u8m1_b8(va, (uint8_t)'z', vl), vl);
        vbool8_t m_a_alpha = __riscv_vmor_mm_b8(m_a_upper, m_a_lower, vl);
        vbool8_t m_a_other = __riscv_vmnot_m_b8(m_a_alpha, vl);

        vbool8_t m_b_upper = __riscv_vmand_mm_b8(
            __riscv_vmsgeu_vx_u8m1_b8(vb, (uint8_t)'A', vl),
            __riscv_vmsleu_vx_u8m1_b8(vb, (uint8_t)'Z', vl), vl);
        vbool8_t m_b_lower = __riscv_vmand_mm_b8(
            __riscv_vmsgeu_vx_u8m1_b8(vb, (uint8_t)'a', vl),
            __riscv_vmsleu_vx_u8m1_b8(vb, (uint8_t)'z', vl), vl);
        vbool8_t m_b_alpha = __riscv_vmor_mm_b8(m_b_upper, m_b_lower, vl);
        vbool8_t m_b_other = __riscv_vmnot_m_b8(m_b_alpha, vl);

        vacc = __riscv_vadd_vx_i32m4_m(m_a_lower, vacc, 2, vl);
        vuint8m1_t ia = __riscv_vsub_vx_u8m1(va, (uint8_t)'a', vl);
        vuint8m1_t ia_odd = __riscv_vand_vx_u8m1(ia, 1, vl);
        vbool8_t m_a_odd = __riscv_vmsne_vx_u8m1_b8(ia_odd, 0, vl);
        vbool8_t m_a_lower_odd = __riscv_vmand_mm_b8(m_a_lower, m_a_odd, vl);
        vacc = __riscv_vadd_vx_i32m4_m(m_a_lower_odd, vacc, -1, vl);
        vacc = __riscv_vadd_vx_i32m4_m(m_a_upper, vacc, 1, vl);
        vacc = __riscv_vadd_vx_i32m4_m(m_a_other, vacc, -bias, vl);

        vacc = __riscv_vadd_vx_i32m4_m(m_b_lower, vacc, -1, vl);
        vuint8m1_t ib = __riscv_vsub_vx_u8m1(vb, (uint8_t)'a', vl);
        vbool8_t m_mod0 = __riscv_vmseq_vx_u8m1_b8(ib, 0, vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 3, vl), vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 6, vl), vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 9, vl), vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 12, vl), vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 15, vl), vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 18, vl), vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 21, vl), vl);
        m_mod0 = __riscv_vmor_mm_b8(m_mod0, __riscv_vmseq_vx_u8m1_b8(ib, 24, vl), vl);
        vbool8_t m_b_lower_mod0 = __riscv_vmand_mm_b8(m_b_lower, m_mod0, vl);
        vacc = __riscv_vadd_vx_i32m4_m(m_b_lower_mod0, vacc, 1 - bias, vl);
        vacc = __riscv_vadd_vx_i32m4_m(m_b_upper, vacc, -1, vl);
        vacc = __riscv_vadd_vx_i32m4_m(m_b_other, vacc, bias, vl);

        vbool8_t m_eq = __riscv_vmseq_vv_u8m1_b8(va, vb, vl);
        vacc = __riscv_vadd_vx_i32m4_m(m_eq, vacc, bias, vl);

        vuint8m1_t va_norm = __riscv_vadd_vx_u8m1_m(m_a_upper, va, (uint8_t)0x20, vl);
        vuint8m1_t vb_norm = __riscv_vadd_vx_u8m1_m(m_b_upper, vb, (uint8_t)0x20, vl);
        for (int k = 0; k < 26; ++k) {
            uint8_t ch = (uint8_t)((unsigned char)'a' + (unsigned char)k);
            cnt_a[k] += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(va_norm, ch, vl), vl);
            cnt_b[k] += (int)__riscv_vcpop_m_b8(__riscv_vmseq_vx_u8m1_b8(vb_norm, ch, vl), vl);
        }

        i += step * (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vacc, vinit, vlmax);
    int tmp[1];
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(tmp, vsum, vl1);
    int score = tmp[0];

    for (int k = 0; k < 26; ++k) {
        int diff = cnt_a[k] - cnt_b[k];
        int total = cnt_a[k] + cnt_b[k];

        if (diff < 0) {
            diff = -diff;
        }
        score += diff * (k + 1);

        if (total > max_total) {
            max_total = total;
            max_idx = k;
        }
    }

    if (peak_letter) {
        *peak_letter = max_idx;
    }

    return score;
}
