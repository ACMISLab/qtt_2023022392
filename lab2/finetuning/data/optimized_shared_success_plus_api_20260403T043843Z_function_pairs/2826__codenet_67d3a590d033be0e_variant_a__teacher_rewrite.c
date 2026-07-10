/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2826
 * Dataset record id: teacher::codenet_67d3a590d033be0e_variant_a::grounded_direct_v1
 * sample_id: codenet_67d3a590d033be0e_variant_a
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
int count_strided_monotone_segments(const int *arr, int n, int stride, int sum_limit, int *lane_score) {
    if (arr == 0 || lane_score == 0 || n <= 0 || stride <= 0 || sum_limit < 0) {
        return 0;
    }

    int total = 0;
    for (int lane = 0; lane < stride; ++lane) {
        int run_sum = 0;
        int run_len = 0;
        int prev = 0;
        int has_prev = 0;
        int lane_total = 0;

        for (int idx = lane; idx < n; idx += stride) {
            int value = *(arr + idx);

            if (!has_prev || value > prev) {
                run_sum += value;
                run_len += 1;
            } else {
                if (run_len > 1 && run_sum <= sum_limit) {
                    lane_total += run_len - 1;
                }
                run_sum = value;
                run_len = 1;
            }

            if (run_sum > sum_limit) {
                run_sum = value;
                run_len = 1;
            }

            prev = value;
            has_prev = 1;
        }

        if (run_len > 1 && run_sum <= sum_limit) {
            lane_total += run_len - 1;
        }

        lane_score[lane] = lane_total;
        total += lane_total;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_monotone_segments(const int *arr, int n, int stride, int sum_limit, int *lane_score)
{
    if (arr == 0 || lane_score == 0 || n <= 0 || stride <= 0 || sum_limit < 0) {
        return 0;
    }

    int total = 0;

    int lane_base = 0;
    while (lane_base < stride) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - lane_base));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        vint32m1_t vrun_sum = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vrun_len = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vprev = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t vhas_prev = __riscv_vmclr_m_b32(vl);
        vint32m1_t vlane_total = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

        for (long base = (long)lane_base; base < (long)n; base += (long)stride) {
            const long remaining = (long)n - base;
            const size_t active = remaining < (long)vl ? (size_t)remaining : vl;

            vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)active, vl);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(mactive, (const int32_t *)(arr + base), vl);

            vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(v, vprev, vl);
            vbool32_t m_not_gt = __riscv_vmnot_m_b32(m_gt, vl);
            vbool32_t m_else = __riscv_vmand_mm_b32(mactive, __riscv_vmand_mm_b32(vhas_prev, m_not_gt, vl), vl);
            vbool32_t m_inc = __riscv_vmand_mm_b32(mactive, __riscv_vmor_mm_b32(__riscv_vmnot_m_b32(vhas_prev, vl), m_gt, vl), vl);

            vbool32_t m_len_gt1 = __riscv_vmsgt_vx_i32m1_b32(vrun_len, 1, vl);
            vbool32_t m_sum_le = __riscv_vmsle_vx_i32m1_b32(vrun_sum, sum_limit, vl);
            vbool32_t m_add_prev = __riscv_vmand_mm_b32(m_else, __riscv_vmand_mm_b32(m_len_gt1, m_sum_le, vl), vl);

            vint32m1_t vlen_m1 = __riscv_vsub_vx_i32m1(vrun_len, 1, vl);
            vlane_total = __riscv_vadd_vv_i32m1_m(m_add_prev, vlane_total, vlen_m1, vl);

            const vint32m1_t vrun_sum_inc = __riscv_vadd_vv_i32m1(vrun_sum, v, vl);
            const vint32m1_t vrun_len_inc = __riscv_vadd_vx_i32m1(vrun_len, 1, vl);

            vrun_sum = __riscv_vmerge_vvm_i32m1(vrun_sum, vrun_sum_inc, m_inc, vl);
            vrun_len = __riscv_vmerge_vvm_i32m1(vrun_len, vrun_len_inc, m_inc, vl);
            vrun_sum = __riscv_vmerge_vvm_i32m1(vrun_sum, v, m_else, vl);
            vrun_len = __riscv_vmerge_vvm_i32m1(vrun_len, vone, m_else, vl);

            vbool32_t m_exceed = __riscv_vmand_mm_b32(mactive, __riscv_vmsgt_vx_i32m1_b32(vrun_sum, sum_limit, vl), vl);
            vrun_sum = __riscv_vmerge_vvm_i32m1(vrun_sum, v, m_exceed, vl);
            vrun_len = __riscv_vmerge_vvm_i32m1(vrun_len, vone, m_exceed, vl);

            vprev = __riscv_vmerge_vvm_i32m1(vprev, v, mactive, vl);
            vhas_prev = __riscv_vmor_mm_b32(vhas_prev, mactive, vl);
        }

        vbool32_t m_end_len_gt1 = __riscv_vmsgt_vx_i32m1_b32(vrun_len, 1, vl);
        vbool32_t m_end_sum_le = __riscv_vmsle_vx_i32m1_b32(vrun_sum, sum_limit, vl);
        vbool32_t m_end = __riscv_vmand_mm_b32(m_end_len_gt1, m_end_sum_le, vl);
        vint32m1_t vrunlen_m1_end = __riscv_vsub_vx_i32m1(vrun_len, 1, vl);
        vlane_total = __riscv_vadd_vv_i32m1_m(m_end, vlane_total, vrunlen_m1_end, vl);

        __riscv_vse32_v_i32m1(lane_score + lane_base, vlane_total, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vlane_total, vzero, vl);
        total += __riscv_vmv_x_s_i32m1_i32(vred);

        lane_base += (int)vl;
    }

    return total;
}
