/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3886
 * Dataset record id: teacher::codenet_949b176dfde604c4_variant_a::grounded_direct_v1
 * sample_id: codenet_949b176dfde604c4_variant_a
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
int reduce_strided_increasing(const int *a, int n, int stride, int *lane_scores, int lane_scores_len)
{
    if (a == 0 || lane_scores == 0 || n <= 0 || stride <= 0 || lane_scores_len <= 0) {
        return 0;
    }

    int active_lanes = stride < lane_scores_len ? stride : lane_scores_len;
    int total = 0;

    for (int lane = 0; lane < lane_scores_len; ++lane) {
        lane_scores[lane] = 0;
    }

    for (int lane = 0; lane < active_lanes; ++lane) {
        int prev = 0;
        int has_prev = 0;
        int score = 0;

        for (int i = lane; i < n; i += stride) {
            int v = a[i];
            if (!has_prev || v > prev) {
                score += v;
                prev = v;
                has_prev = 1;
            } else if (v == prev) {
                score += v / 2;
            } else {
                int gap = prev - v;
                if (gap > 2) {
                    score -= gap;
                    prev = v;
                }
            }
        }

        lane_scores[lane] = score;
        total += score;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_increasing(const int *a, int n, int stride, int *lane_scores, int lane_scores_len)
{
    if (a == 0 || lane_scores == 0 || n <= 0 || stride <= 0 || lane_scores_len <= 0) {
        return 0;
    }

    int active_lanes = stride < lane_scores_len ? stride : lane_scores_len;
    int total = 0;

    for (int lane = 0; lane < lane_scores_len; ++lane) {
        lane_scores[lane] = 0;
    }
    if (active_lanes <= 0) {
        return 0;
    }

    int prev_buf[active_lanes];
    int has_prev_buf[active_lanes];
    int score_buf[active_lanes];

    for (int lane = 0; lane < active_lanes; ++lane) {
        prev_buf[lane] = 0;
        has_prev_buf[lane] = 0;
        score_buf[lane] = 0;
    }

    for (int base = 0; base < n; base += stride) {
        int lanes_this = n - base;
        if (lanes_this > active_lanes) {
            lanes_this = active_lanes;
        }

        for (int lane_base = 0; lane_base < lanes_this; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lanes_this - lane_base));
            const int32_t *a_ptr = (const int32_t *)(a + base + lane_base);
            vint32m1_t vv = __riscv_vle32_v_i32m1(a_ptr, vl);

            int32_t *prev_ptr = (int32_t *)(prev_buf + lane_base);
            int32_t *has_ptr = (int32_t *)(has_prev_buf + lane_base);
            int32_t *score_ptr = (int32_t *)(score_buf + lane_base);
            vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)prev_ptr, vl);
            vint32m1_t vhas = __riscv_vle32_v_i32m1((const int32_t *)has_ptr, vl);
            vint32m1_t vscore = __riscv_vle32_v_i32m1((const int32_t *)score_ptr, vl);

            vbool32_t m_no_prev = __riscv_vmseq_vx_i32m1_b32(vhas, 0, vl);
            vbool32_t m_gt_prev = __riscv_vmslt_vv_i32m1_b32(vprev, vv, vl);
            vbool32_t m_take = __riscv_vmor_mm_b32(m_no_prev, m_gt_prev, vl);

            vscore = __riscv_vadd_vv_i32m1_m(m_take, vscore, vv, vl);
            vprev = __riscv_vmerge_vvm_i32m1(vprev, vv, m_take, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vhas = __riscv_vmerge_vvm_i32m1(vhas, vone, m_take, vl);

            vbool32_t m_else = __riscv_vmnot_m_b32(m_take, vl);
            vbool32_t m_eq_prev = __riscv_vmseq_vv_i32m1_b32(vv, vprev, vl);
            vbool32_t m_eq = __riscv_vmand_mm_b32(m_else, m_eq_prev, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vv, 1, vl);
            vint32m1_t vodd = __riscv_vand_vx_i32m1(vv, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
            vbool32_t m_corr = __riscv_vmand_mm_b32(m_neg, m_odd, vl);
            vhalf = __riscv_vadd_vx_i32m1_m(m_corr, vhalf, 1, vl);

            vscore = __riscv_vadd_vv_i32m1_m(m_eq, vscore, vhalf, vl);

            vbool32_t m_not_eq_prev = __riscv_vmnot_m_b32(m_eq_prev, vl);
            vbool32_t m_decrease = __riscv_vmand_mm_b32(m_else, m_not_eq_prev, vl);
            vint32m1_t vgap = __riscv_vsub_vv_i32m1(vprev, vv, vl);
            vbool32_t m_gap_lt3 = __riscv_vmslt_vx_i32m1_b32(vgap, 3, vl);
            vbool32_t m_gap_ge3 = __riscv_vmnot_m_b32(m_gap_lt3, vl);
            vbool32_t m_gap = __riscv_vmand_mm_b32(m_decrease, m_gap_ge3, vl);

            vscore = __riscv_vsub_vv_i32m1_m(m_gap, vscore, vgap, vl);
            vprev = __riscv_vmerge_vvm_i32m1(vprev, vv, m_gap, vl);

            __riscv_vse32_v_i32m1(prev_ptr, vprev, vl);
            __riscv_vse32_v_i32m1(has_ptr, vhas, vl);
            __riscv_vse32_v_i32m1(score_ptr, vscore, vl);

            lane_base += (int)vl;
        }
    }

    for (int lane = 0; lane < active_lanes; ++lane) {
        lane_scores[lane] = score_buf[lane];
        total += score_buf[lane];
    }

    return total;
}
