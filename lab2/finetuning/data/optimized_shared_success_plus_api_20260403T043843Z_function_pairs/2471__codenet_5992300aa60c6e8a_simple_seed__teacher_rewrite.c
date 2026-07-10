/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2471
 * Dataset record id: teacher::codenet_5992300aa60c6e8a_simple_seed::grounded_direct_v1
 * sample_id: codenet_5992300aa60c6e8a_simple_seed
 * split: train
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
void select_best_rectangle(const int *hs, const int *ws, int n, int *resh, int *resw) {
    int best_h = 150;
    int best_w = 150;
    int best_score = best_h * best_w;
    for (int i = 0; i < n; ++i) {
        int ah = hs[i];
        int aw = ws[i];
        int valid = (ah >= 1 && ah <= 150 && aw > ah && aw <= 150);
        int score = ah * aw;
        int better = (score < best_score) || (score == best_score && (ah < best_h || (ah == best_h && aw < best_w)));
        if (valid && better) {
            best_h = ah;
            best_w = aw;
            best_score = score;
        }
    }
    *resh = best_h;
    *resw = best_w;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void select_best_rectangle(const int *hs, const int *ws, int n, int *resh, int *resw)
{
    int best_h = 150;
    int best_w = 150;

    if (n > 0) {
        uint32_t best_key = ((uint32_t)(best_h * best_w) << 16) | ((uint32_t)best_h << 8) | (uint32_t)best_w;
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vmin = __riscv_vmv_v_x_u32m1(best_key, vl);
        vuint32m1_t vsentinel = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);

        for (size_t i = 0; i < (size_t)n; i += vl) {
            size_t remaining = (size_t)n - i;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

            vint32m1_t vh = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(hs + i), vl);
            vint32m1_t vw = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(ws + i), vl);

            vbool32_t m_h_ge1 = __riscv_vmsge_vx_i32m1_b32(vh, 1, vl);
            vbool32_t m_h_le150 = __riscv_vmsle_vx_i32m1_b32(vh, 150, vl);
            vbool32_t m_w_gt_h = __riscv_vmsgt_vv_i32m1_b32(vw, vh, vl);
            vbool32_t m_w_le150 = __riscv_vmsle_vx_i32m1_b32(vw, 150, vl);

            vbool32_t valid = __riscv_vmand_mm_b32(m_h_ge1, m_h_le150, vl);
            valid = __riscv_vmand_mm_b32(valid, m_w_gt_h, vl);
            valid = __riscv_vmand_mm_b32(valid, m_w_le150, vl);
            valid = __riscv_vmand_mm_b32(valid, m, vl);

            vint32m1_t vscore_s = __riscv_vmul_vv_i32m1(vh, vw, vl);
            vuint32m1_t vscore = __riscv_vreinterpret_v_i32m1_u32m1(vscore_s);
            vuint32m1_t uh = __riscv_vreinterpret_v_i32m1_u32m1(vh);
            vuint32m1_t uw = __riscv_vreinterpret_v_i32m1_u32m1(vw);

            vuint32m1_t vkey = __riscv_vsll_vx_u32m1(vscore, 16, vl);
            vkey = __riscv_vor_vv_u32m1(vkey, __riscv_vsll_vx_u32m1(uh, 8, vl), vl);
            vkey = __riscv_vor_vv_u32m1(vkey, uw, vl);
            vkey = __riscv_vmerge_vvm_u32m1(vsentinel, vkey, valid, vl);

            vmin = __riscv_vminu_vv_u32m1(vmin, vkey, vl);
        }

        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        vuint32m1_t seed = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl1);
        vuint32m1_t vres = __riscv_vredminu_vs_u32m1_u32m1(vmin, seed, vl);
        uint32_t min_key;
        __riscv_vse32_v_u32m1(&min_key, vres, vl1);

        best_h = (int)((min_key >> 8) & 0xFFu);
        best_w = (int)(min_key & 0xFFu);
    }

    *resh = best_h;
    *resw = best_w;
}
