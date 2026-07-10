/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1401
 * Dataset record id: teacher::codenet_3267a2f8dbba8425_variant_a::grounded_direct_v1
 * sample_id: codenet_3267a2f8dbba8425_variant_a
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
int score_strided_subsequence(const int *a, int n, const int *b, int m, int stride, int near_threshold, int *dp) {
    int best = 0;
    int j;

    if (a == 0 || b == 0 || dp == 0 || n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (near_threshold < 0) {
        near_threshold = -near_threshold;
    }

    for (j = 0; j <= m; ++j) {
        dp[j] = 0;
    }

    for (int i = 0; i < n; i += stride) {
        int prev_diag = 0;
        int ai = a[i];

        for (j = 1; j <= m; ++j) {
            int up = dp[j];
            int left = dp[j - 1];
            int bj = b[j - 1];
            int diag_score = prev_diag;
            int diff = ai - bj;

            if (diff < 0) {
                diff = -diff;
            }

            if (ai == bj) {
                diag_score += 3;
            } else if (diff <= near_threshold) {
                diag_score += 1;
            } else {
                diag_score -= 2;
            }

            int candidate = diag_score;
            if (up - 1 > candidate) {
                candidate = up - 1;
            }
            if (left - 1 > candidate) {
                candidate = left - 1;
            }
            if (candidate < 0) {
                candidate = 0;
            }

            dp[j] = candidate;
            if (candidate > best) {
                best = candidate;
            }

            prev_diag = up;
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_subsequence(const int *a, int n, const int *b, int m, int stride, int near_threshold, int *dp)
{
    if (a == 0 || b == 0 || dp == 0 || n <= 0 || m <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (near_threshold < 0) {
        near_threshold = -near_threshold;
    }

    {
        int count = m + 1;
        for (int j = 0; j < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp + j), vz, vl);
            j += (int)vl;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vneg_inf = __riscv_vmv_v_x_i32m1((int32_t)0x80000000u, vlmax);
    vint32m1_t vmax_acc = vzero;

    for (int i = 0; i < n; i += stride) {
        int32_t prev_diag = 0;
        int32_t left_prev = 0;
        const int32_t ai = (int32_t)a[i];

        for (int j = 1; j <= m; ) {
            const size_t rem = (size_t)(m - j + 1);
            const size_t active = (rem < vlmax) ? rem : vlmax;
            const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)active, vlmax);
            const vbool32_t m_inactive = __riscv_vmnot_m_b32(m_active, vlmax);

            vint32m1_t vb = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(b + (j - 1)), vlmax);
            vb = __riscv_vmerge_vxm_i32m1(vb, 0, m_inactive, vlmax);

            vint32m1_t vup = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(dp + j), vlmax);
            vup = __riscv_vmerge_vxm_i32m1(vup, 0, m_inactive, vlmax);

            const vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vup, prev_diag, vlmax);

            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vb, ai, vlmax);
            const vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vlmax);
            const vint32m1_t vdiff_neg = __riscv_vneg_v_i32m1(vdiff, vlmax);
            vdiff = __riscv_vmerge_vvm_i32m1(vdiff, vdiff_neg, m_neg, vlmax);

            const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vb, ai, vlmax);
            const vbool32_t m_near = __riscv_vmsle_vx_i32m1_b32(vdiff, (int32_t)near_threshold, vlmax);

            vint32m1_t vscore = __riscv_vmv_v_x_i32m1(-2, vlmax);
            vscore = __riscv_vmerge_vxm_i32m1(vscore, 1, m_near, vlmax);
            vscore = __riscv_vmerge_vxm_i32m1(vscore, 3, m_eq, vlmax);

            const vint32m1_t vdiag = __riscv_vadd_vv_i32m1(vprev, vscore, vlmax);
            const vint32m1_t vupm1 = __riscv_vadd_vx_i32m1(vup, -1, vlmax);

            vint32m1_t vbase = __riscv_vmax_vv_i32m1(vdiag, vupm1, vlmax);
            vbase = __riscv_vmax_vx_i32m1(vbase, 0, vlmax);

            const vint32m1_t vval = __riscv_vadd_vv_i32m1(vbase, vid_i32, vlmax);

            vint32m1_t vscan = vval;
            for (size_t off = 1; off < vlmax; off <<= 1) {
                const vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vneg_inf, vscan, off, vlmax);
                vscan = __riscv_vmax_vv_i32m1(vscan, vshift, vlmax);
            }

            const int32_t carry = left_prev - 1;
            const vint32m1_t vcarry = __riscv_vmv_v_x_i32m1(carry, vlmax);
            vscan = __riscv_vmax_vv_i32m1(vscan, vcarry, vlmax);

            vint32m1_t vdp_new = __riscv_vsub_vv_i32m1(vscan, vid_i32, vlmax);
            vdp_new = __riscv_vmax_vx_i32m1(vdp_new, 0, vlmax);
            vdp_new = __riscv_vmerge_vxm_i32m1(vdp_new, 0, m_inactive, vlmax);

            vmax_acc = __riscv_vmax_vv_i32m1(vmax_acc, vdp_new, vlmax);
            __riscv_vse32_v_i32m1_m(m_active, (int32_t *)(dp + j), vdp_new, vlmax);

            const vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vdp_new, active - 1, vlmax);
            left_prev = (int32_t)__riscv_vmv_x_s_i32m1_i32(vlast);

            const vint32m1_t vlast_up = __riscv_vslidedown_vx_i32m1(vup, active - 1, vlmax);
            prev_diag = (int32_t)__riscv_vmv_x_s_i32m1_i32(vlast_up);

            j += (int)active;
        }
    }

    const vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax_acc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
