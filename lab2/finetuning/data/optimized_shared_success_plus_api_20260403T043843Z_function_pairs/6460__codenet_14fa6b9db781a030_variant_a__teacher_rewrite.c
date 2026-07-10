/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6460
 * Dataset record id: teacher::codenet_14fa6b9db781a030_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_14fa6b9db781a030_variant_a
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
int score_strided_guess(const int *reference, const int *candidate, int n, int stride, int radius, int *exact_hits, int *shift_hits) {
    int exact = 0;
    int shifted = 0;
    int score = 0;

    if (!reference || !candidate || n <= 0) {
        if (exact_hits) {
            *exact_hits = 0;
        }
        if (shift_hits) {
            *shift_hits = 0;
        }
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }
    if (radius < 1) {
        radius = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int v = reference[i];
        int abs_v = (v >= 0) ? v : -v;

        if (v == candidate[i]) {
            exact += 1;
            score += abs_v + 2;
            continue;
        }

        int found = 0;
        for (int d = 1; d <= radius; ++d) {
            int r = i + d * stride;
            if (r < n && v == candidate[r]) {
                shifted += 1;
                score += (abs_v / 2) + 1;
                found = 1;
                break;
            }

            int l = i - d * stride;
            if (l >= 0 && v == candidate[l]) {
                shifted += 1;
                score += (abs_v / 2) + 1;
                found = 1;
                break;
            }
        }

        if (!found) {
            score -= (abs_v % 7) + 1;
        }
    }

    if (exact_hits) {
        *exact_hits = exact;
    }
    if (shift_hits) {
        *shift_hits = shifted;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_guess(const int *reference, const int *candidate, int n, int stride, int radius, int *exact_hits, int *shift_hits)
{
    int exact_s = 0;
    int shifted_s = 0;
    int score_s = 0;

    if (!reference || !candidate || n <= 0) {
        if (exact_hits) {
            *exact_hits = 0;
        }
        if (shift_hits) {
            *shift_hits = 0;
        }
        return 0;
    }

    if (stride < 1) {
        stride = 1;
    }
    if (radius < 1) {
        radius = 1;
    }

    const int count = 1 + (n - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int t = 0;
    const int prefix_end = (radius < count) ? radius : count;
    for (; t < prefix_end; ++t) {
        const int i = t * stride;
        const int v = reference[i];
        const int abs_v = (v >= 0) ? v : -v;

        if (v == candidate[i]) {
            exact_s += 1;
            score_s += abs_v + 2;
            continue;
        }

        int found = 0;
        for (int d = 1; d <= radius; ++d) {
            const int r = i + d * stride;
            if (r < n && v == candidate[r]) {
                shifted_s += 1;
                score_s += (abs_v / 2) + 1;
                found = 1;
                break;
            }
            const int l = i - d * stride;
            if (l >= 0 && v == candidate[l]) {
                shifted_s += 1;
                score_s += (abs_v / 2) + 1;
                found = 1;
                break;
            }
        }
        if (!found) {
            score_s -= (abs_v % 7) + 1;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc_score = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_exact = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_shift = __riscv_vmv_v_x_i32m1(0, vlmax);

    int vector_end = count - radius;
    if (vector_end < t) {
        vector_end = t;
    }

    for (; t < vector_end; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(vector_end - t));
        const int *ref_base = reference + (ptrdiff_t)t * (ptrdiff_t)stride;
        const int *cand_base = candidate + (ptrdiff_t)t * (ptrdiff_t)stride;

        const vint32m1_t vref = __riscv_vlse32_v_i32m1(ref_base, byte_stride, vl);
        const vint32m1_t vc0 = __riscv_vlse32_v_i32m1(cand_base, byte_stride, vl);

        const vbool32_t m_exact = __riscv_vmseq_vv_i32m1_b32(vref, vc0, vl);
        vbool32_t found = m_exact;

        for (int d = 1; d <= radius; ++d) {
            const int *cand_r = cand_base + (ptrdiff_t)d * (ptrdiff_t)stride;
            const int *cand_l = cand_base - (ptrdiff_t)d * (ptrdiff_t)stride;

            const vint32m1_t vr = __riscv_vlse32_v_i32m1(cand_r, byte_stride, vl);
            const vint32m1_t vlv = __riscv_vlse32_v_i32m1(cand_l, byte_stride, vl);

            const vbool32_t mr = __riscv_vmseq_vv_i32m1_b32(vr, vref, vl);
            const vbool32_t ml = __riscv_vmseq_vv_i32m1_b32(vlv, vref, vl);
            const vbool32_t mm = __riscv_vmor_mm_b32(mr, ml, vl);
            const vbool32_t new_match = __riscv_vmandn_mm_b32(mm, found, vl);
            found = __riscv_vmor_mm_b32(found, new_match, vl);
        }

        const vbool32_t m_shift = __riscv_vmandn_mm_b32(found, m_exact, vl);

        const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vref, 0, vl);
        const vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vref, 0, vl);
        const vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vref, vneg, m_neg, vl);

        const vint32m1_t v_exact_score = __riscv_vadd_vx_i32m1(vabs, 2, vl);
        const vint32m1_t v_half = __riscv_vsra_vx_i32m1(vabs, 1, vl);
        const vint32m1_t v_shift_score = __riscv_vadd_vx_i32m1(v_half, 1, vl);
        const vint32m1_t vrem7 = __riscv_vrem_vx_i32m1(vabs, 7, vl);
        const vint32m1_t vpen = __riscv_vadd_vx_i32m1(vrem7, 1, vl);
        const vint32m1_t v_penalty = __riscv_vrsub_vx_i32m1(vpen, 0, vl);

        vint32m1_t vcontrib = v_penalty;
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, v_shift_score, m_shift, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, v_exact_score, m_exact, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vone_exact = __riscv_vmerge_vxm_i32m1(vzero, 1, m_exact, vl);
        const vint32m1_t vone_shift = __riscv_vmerge_vxm_i32m1(vzero, 1, m_shift, vl);

        vacc_score = __riscv_vadd_vv_i32m1(vacc_score, vcontrib, vl);
        vacc_exact = __riscv_vadd_vv_i32m1(vacc_exact, vone_exact, vl);
        vacc_shift = __riscv_vadd_vv_i32m1(vacc_shift, vone_shift, vl);

        t += (int)vl;
    }

    for (; t < count; ++t) {
        const int i = t * stride;
        const int v = reference[i];
        const int abs_v = (v >= 0) ? v : -v;

        if (v == candidate[i]) {
            exact_s += 1;
            score_s += abs_v + 2;
            continue;
        }

        int found = 0;
        for (int d = 1; d <= radius; ++d) {
            const int r = i + d * stride;
            if (r < n && v == candidate[r]) {
                shifted_s += 1;
                score_s += (abs_v / 2) + 1;
                found = 1;
                break;
            }
            const int l = i - d * stride;
            if (l >= 0 && v == candidate[l]) {
                shifted_s += 1;
                score_s += (abs_v / 2) + 1;
                found = 1;
                break;
            }
        }
        if (!found) {
            score_s -= (abs_v % 7) + 1;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red_score = __riscv_vredsum_vs_i32m1_i32m1(vacc_score, vzero, vlmax);
    const vint32m1_t red_exact = __riscv_vredsum_vs_i32m1_i32m1(vacc_exact, vzero, vlmax);
    const vint32m1_t red_shift = __riscv_vredsum_vs_i32m1_i32m1(vacc_shift, vzero, vlmax);

    const int score = score_s + __riscv_vmv_x_s_i32m1_i32(red_score);
    const int exact = exact_s + __riscv_vmv_x_s_i32m1_i32(red_exact);
    const int shifted = shifted_s + __riscv_vmv_x_s_i32m1_i32(red_shift);

    if (exact_hits) {
        *exact_hits = exact;
    }
    if (shift_hits) {
        *shift_hits = shifted;
    }

    return score;
}
