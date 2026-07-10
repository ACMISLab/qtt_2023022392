/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6963
 * Dataset record id: teacher::codenet_954f73063cb9c2fb_simple_seed::grounded_direct_v1
 * sample_id: codenet_954f73063cb9c2fb_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int select_best_rectangle(const int *cands, int count, int given_score, int given_h, int *ans_hw) {
    int best_score = 2147483647;
    int best_h = 2147483647;
    int best_w = 0;
    for (int i = 0; i < count; ++i) {
        int h = cands[i * 3];
        int w = cands[i * 3 + 1];
        int score = cands[i * 3 + 2];
        int above_given = (score > given_score) || (score == given_score && h > given_h);
        int below_best = (score < best_score) || (score == best_score && h < best_h);
        if (w > h && above_given && below_best) {
            best_score = score;
            best_h = h;
            best_w = w;
        }
    }
    ans_hw[0] = best_h;
    ans_hw[1] = best_w;
    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_best_rectangle(const int *cands, int count, int given_score, int given_h, int *ans_hw)
{
    int best_score = 2147483647;
    int best_h = 2147483647;
    int best_w = 0;

    if (count > 0) {
        const int32_t *base = (const int32_t *)cands;
        const ptrdiff_t stride = (ptrdiff_t)(3 * (ptrdiff_t)sizeof(int32_t));

        size_t vl0 = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t acc_score = __riscv_vmv_v_x_i32m1(2147483647, vl0);
        vint32m1_t acc_h = __riscv_vmv_v_x_i32m1(2147483647, vl0);
        vint32m1_t acc_w = __riscv_vmv_v_x_i32m1(0, vl0);
        vuint32m1_t acc_idx = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl0);
        vuint32m1_t vid0 = __riscv_vid_v_u32m1(vl0);

        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            const int32_t *p = base + (size_t)i * 3u;

            vint32m1_t h = __riscv_vlse32_v_i32m1(p + 0, stride, vl);
            vint32m1_t w = __riscv_vlse32_v_i32m1(p + 1, stride, vl);
            vint32m1_t score = __riscv_vlse32_v_i32m1(p + 2, stride, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);

            vbool32_t m_wh = __riscv_vmsgt_vv_i32m1_b32(w, h, vl);
            vbool32_t m_sgt = __riscv_vmsgt_vx_i32m1_b32(score, given_score, vl);
            vbool32_t m_seq = __riscv_vmseq_vx_i32m1_b32(score, given_score, vl);
            vbool32_t m_hgt = __riscv_vmsgt_vx_i32m1_b32(h, given_h, vl);
            vbool32_t m_eq_and = __riscv_vmand_mm_b32(m_seq, m_hgt, vl);
            vbool32_t m_above = __riscv_vmor_mm_b32(m_sgt, m_eq_and, vl);
            vbool32_t valid = __riscv_vmand_mm_b32(m_wh, m_above, vl);

            vbool32_t m_score_lt = __riscv_vmslt_vv_i32m1_b32(score, acc_score, vl);
            vbool32_t m_score_eq = __riscv_vmseq_vv_i32m1_b32(score, acc_score, vl);
            vbool32_t m_h_lt = __riscv_vmslt_vv_i32m1_b32(h, acc_h, vl);
            vbool32_t m_h_eq = __riscv_vmseq_vv_i32m1_b32(h, acc_h, vl);
            vbool32_t m_idx_lt = __riscv_vmsltu_vv_u32m1_b32(idx, acc_idx, vl);

            vbool32_t m_eq_and_idx = __riscv_vmand_mm_b32(m_h_eq, m_idx_lt, vl);
            vbool32_t m_h_cmp = __riscv_vmor_mm_b32(m_h_lt, m_eq_and_idx, vl);
            vbool32_t m_eq_and_h = __riscv_vmand_mm_b32(m_score_eq, m_h_cmp, vl);
            vbool32_t m_cmp = __riscv_vmor_mm_b32(m_score_lt, m_eq_and_h, vl);
            vbool32_t better = __riscv_vmand_mm_b32(valid, m_cmp, vl);

            acc_score = __riscv_vmerge_vvm_i32m1(acc_score, score, better, vl);
            acc_h = __riscv_vmerge_vvm_i32m1(acc_h, h, better, vl);
            acc_w = __riscv_vmerge_vvm_i32m1(acc_w, w, better, vl);
            acc_idx = __riscv_vmerge_vvm_u32m1(acc_idx, idx, better, vl);

            i += (int)vl;
        }

        __riscv_vsetvl_e32m1(vl0);
        for (size_t offset = vl0 / 2; offset > 0; offset >>= 1) {
            vbool32_t inrange = __riscv_vmsltu_vx_u32m1_b32(vid0, (uint32_t)offset, vl0);

            vint32m1_t s_score = __riscv_vslidedown_vx_i32m1(acc_score, offset, vl0);
            vint32m1_t s_h = __riscv_vslidedown_vx_i32m1(acc_h, offset, vl0);
            vint32m1_t s_w = __riscv_vslidedown_vx_i32m1(acc_w, offset, vl0);
            vuint32m1_t s_idx = __riscv_vslidedown_vx_u32m1(acc_idx, offset, vl0);

            vbool32_t m_score_lt = __riscv_vmslt_vv_i32m1_b32(s_score, acc_score, vl0);
            vbool32_t m_score_eq = __riscv_vmseq_vv_i32m1_b32(s_score, acc_score, vl0);
            vbool32_t m_h_lt = __riscv_vmslt_vv_i32m1_b32(s_h, acc_h, vl0);
            vbool32_t m_h_eq = __riscv_vmseq_vv_i32m1_b32(s_h, acc_h, vl0);
            vbool32_t m_idx_lt = __riscv_vmsltu_vv_u32m1_b32(s_idx, acc_idx, vl0);

            vbool32_t m_eq_and_idx = __riscv_vmand_mm_b32(m_h_eq, m_idx_lt, vl0);
            vbool32_t m_h_cmp = __riscv_vmor_mm_b32(m_h_lt, m_eq_and_idx, vl0);
            vbool32_t m_eq_and_h = __riscv_vmand_mm_b32(m_score_eq, m_h_cmp, vl0);
            vbool32_t m_cmp = __riscv_vmor_mm_b32(m_score_lt, m_eq_and_h, vl0);
            vbool32_t better = __riscv_vmand_mm_b32(inrange, m_cmp, vl0);

            acc_score = __riscv_vmerge_vvm_i32m1(acc_score, s_score, better, vl0);
            acc_h = __riscv_vmerge_vvm_i32m1(acc_h, s_h, better, vl0);
            acc_w = __riscv_vmerge_vvm_i32m1(acc_w, s_w, better, vl0);
            acc_idx = __riscv_vmerge_vvm_u32m1(acc_idx, s_idx, better, vl0);
        }

        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(&best_score, acc_score, vl1);
        __riscv_vse32_v_i32m1(&best_h, acc_h, vl1);
        __riscv_vse32_v_i32m1(&best_w, acc_w, vl1);
    }

    ans_hw[0] = best_h;
    ans_hw[1] = best_w;
    return best_score;
}
