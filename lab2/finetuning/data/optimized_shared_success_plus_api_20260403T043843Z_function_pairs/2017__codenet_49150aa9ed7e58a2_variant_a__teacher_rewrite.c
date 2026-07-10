/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2017
 * Dataset record id: teacher::codenet_49150aa9ed7e58a2_variant_a::grounded_direct_v1
 * sample_id: codenet_49150aa9ed7e58a2_variant_a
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
int reduce_strided_channels(const int *x, int n, int stride, int threshold,
                            long long *sum_above, int *min_index, int *min_value) {
    if (!x || !sum_above || !min_index || !min_value || n <= 0 || stride <= 0) {
        return -1;
    }

    int best_lane = -1;
    long long best_score = 0;
    int best_ready = 0;

    for (int lane = 0; lane < stride; ++lane) {
        long long score = 0;
        int lane_min_idx = -1;
        int lane_min_val = 0;

        for (int i = lane; i < n; i += stride) {
            int v = x[i];

            if (v > threshold) {
                score += (long long)(v - threshold);
            }

            if (lane_min_idx < 0 || v < lane_min_val || (v == lane_min_val && i < lane_min_idx)) {
                lane_min_val = v;
                lane_min_idx = i;
            }
        }

        sum_above[lane] = score;
        min_index[lane] = lane_min_idx;
        min_value[lane] = lane_min_val;

        if (lane_min_idx >= 0) {
            if (!best_ready || score > best_score ||
                (score == best_score && lane_min_val < min_value[best_lane])) {
                best_score = score;
                best_lane = lane;
                best_ready = 1;
            }
        }
    }

    return best_lane;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_channels(const int *x, int n, int stride, int threshold,
                            long long *sum_above, int *min_index, int *min_value)
{
    if (!x || !sum_above || !min_index || !min_value || n <= 0 || stride <= 0) {
        return -1;
    }

    for (int lane_base = 0; lane_base < stride; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - lane_base));
        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);

        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
        vint32m1_t vmin_val = __riscv_vmv_v_x_i32m1(0, vl);
        vuint32m1_t vmin_idx = __riscv_vmv_v_x_u32m1((uint32_t)-1, vl);
        vbool32_t vseen = __riscv_vmclr_m_b32(vl);

        for (int base = lane_base; base < n; base += stride) {
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);
            vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)n, vl);

            const int32_t *px = (const int32_t *)(x + base);
            vint32m1_t vx = __riscv_vle32_v_i32m1_m(m_valid, px, vl);
            vx = __riscv_vmerge_vxm_i32m1(vx, 0, __riscv_vmnot_m_b32(m_valid, vl), vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);
            vbool32_t m_sum = __riscv_vmand_mm_b32(m_valid, m_gt, vl);

            vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vx, threshold, vl);
            vint32m1_t vpos = __riscv_vmerge_vvm_i32m1(vzero32, vdelta, m_sum, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(vpos, vl), vl);

            vbool32_t m_init = __riscv_vmandn_mm_b32(m_valid, vseen, vl);
            vmin_val = __riscv_vmerge_vvm_i32m1(vmin_val, vx, m_init, vl);
            vmin_idx = __riscv_vmerge_vvm_u32m1(vmin_idx, vidx, m_init, vl);
            vseen = __riscv_vmor_mm_b32(vseen, m_valid, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vx, vmin_val, vl);
            vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vx, vmin_val, vl);
            vbool32_t m_idx_lt = __riscv_vmsltu_vv_u32m1_b32(vidx, vmin_idx, vl);
            vbool32_t m_eq_idx_lt = __riscv_vmand_mm_b32(m_eq, m_idx_lt, vl);
            vbool32_t m_better = __riscv_vmor_mm_b32(m_lt, m_eq_idx_lt, vl);
            vbool32_t m_up = __riscv_vmand_mm_b32(m_valid, m_better, vl);

            vmin_val = __riscv_vmerge_vvm_i32m1(vmin_val, vx, m_up, vl);
            vmin_idx = __riscv_vmerge_vvm_u32m1(vmin_idx, vidx, m_up, vl);
        }

        __riscv_vse64_v_i64m2((int64_t *)(sum_above + lane_base), vsum, vl);
        __riscv_vse32_v_i32m1((int32_t *)(min_index + lane_base), __riscv_vreinterpret_v_u32m1_i32m1(vmin_idx), vl);
        __riscv_vse32_v_i32m1((int32_t *)(min_value + lane_base), vmin_val, vl);

        lane_base += (int)vl;
    }

    int best_lane = -1;
    long long best_score = 0;
    int best_ready = 0;

    for (int lane = 0; lane < stride; ++lane) {
        int lane_min_idx = min_index[lane];
        long long score = sum_above[lane];
        int lane_min_val = min_value[lane];

        if (lane_min_idx >= 0) {
            if (!best_ready || score > best_score ||
                (score == best_score && lane_min_val < min_value[best_lane])) {
                best_score = score;
                best_lane = lane;
                best_ready = 1;
            }
        }
    }

    return best_lane;
}
