/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5338
 * Dataset record id: teacher::codenet_d41fd4f0d54be232_variant_a::grounded_direct_v1
 * sample_id: codenet_d41fd4f0d54be232_variant_a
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
int summarize_strided_activity(const int *data, int length, int stride, int threshold, int *active_blocks) {
    if (active_blocks) {
        *active_blocks = 0;
    }
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int score = 0;
    int blocks = 0;
    int in_block = 0;

    for (int i = 0; i < length; i += stride) {
        int v = *(data + i);
        if (v >= threshold) {
            score += v;
            if (i >= stride) {
                int prev = *(data + i - stride);
                if (v > prev) {
                    score += (v - prev);
                }
            }
            if (!in_block) {
                blocks++;
                in_block = 1;
            }
        } else {
            if (in_block) {
                score -= i / stride;
            }
            in_block = 0;
        }
    }

    if (active_blocks) {
        *active_blocks = blocks;
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_activity(const int *data, int length, int stride, int threshold, int *active_blocks)
{
    if (active_blocks) {
        *active_blocks = 0;
    }
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int count = ((length - 1) / stride) + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int score = 0;
    int blocks = 0;
    int prev = 0;

    for (int base = 0; base < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - base));
        const int *ptr = data + (ptrdiff_t)base * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(ptr, byte_stride, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t m_lane_nonzero = __riscv_vmsne_vx_u32m1_b32(vid, 0, vl);
        vbool32_t m_all = __riscv_vmseq_vv_u32m1_b32(vid, vid, vl);
        vbool32_t m_prev_valid = (base == 0) ? m_lane_nonzero : m_all;

        int prev_ins = (base == 0) ? threshold : prev;
        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(v, prev_ins, vl);

        vbool32_t m_act = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);
        vbool32_t m_prevact = __riscv_vmsge_vx_i32m1_b32(vprev, threshold, vl);
        if (base == 0) {
            m_prevact = __riscv_vmand_mm_b32(m_prevact, m_lane_nonzero, vl);
        }

        vbool32_t m_not_prevact = __riscv_vmnot_m_b32(m_prevact, vl);
        vbool32_t m_rise = __riscv_vmand_mm_b32(m_act, m_not_prevact, vl);
        blocks += (int)__riscv_vcpop_m_b32(m_rise, vl);

        vbool32_t m_not_act = __riscv_vmnot_m_b32(m_act, vl);
        vbool32_t m_fall = __riscv_vmand_mm_b32(m_not_act, m_prevact, vl);

        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m_inactive_act = __riscv_vmnot_m_b32(m_act, vl);
        vint32m1_t v_act_vals = __riscv_vmerge_vxm_i32m1(v, 0, m_inactive_act, vl);
        vint32m1_t v_sum_act = __riscv_vredsum_vs_i32m1_i32m1(v_act_vals, v_zero, vl);
        int32_t sum_act = 0;
        __riscv_vse32_v_i32m1(&sum_act, v_sum_act, 1);
        score += (int)sum_act;

        vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(v, vprev, vl);
        vbool32_t m_diff = __riscv_vmand_mm_b32(m_act, m_gt, vl);
        m_diff = __riscv_vmand_mm_b32(m_diff, m_prev_valid, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(v, vprev, vl);
        vbool32_t m_inactive_diff = __riscv_vmnot_m_b32(m_diff, vl);
        vint32m1_t vdiff_vals = __riscv_vmerge_vxm_i32m1(vdiff, 0, m_inactive_diff, vl);
        vint32m1_t v_sum_diff = __riscv_vredsum_vs_i32m1_i32m1(vdiff_vals, v_zero, vl);
        int32_t sum_diff = 0;
        __riscv_vse32_v_i32m1(&sum_diff, v_sum_diff, 1);
        score += (int)sum_diff;

        vbool32_t m_inactive_fall = __riscv_vmnot_m_b32(m_fall, vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);
        vuint32m1_t vfall_idx = __riscv_vmerge_vxm_u32m1(vindex, 0, m_inactive_fall, vl);
        vuint32m1_t v_zero_u = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t v_sum_fall = __riscv_vredsum_vs_u32m1_u32m1(vfall_idx, v_zero_u, vl);
        uint32_t sum_fall = 0;
        __riscv_vse32_v_u32m1(&sum_fall, v_sum_fall, 1);
        score -= (int)sum_fall;

        int last_index = base + (int)vl - 1;
        prev = *(data + (ptrdiff_t)last_index * (ptrdiff_t)stride);
        base += (int)vl;
    }

    if (active_blocks) {
        *active_blocks = blocks;
    }
    return score;
}
