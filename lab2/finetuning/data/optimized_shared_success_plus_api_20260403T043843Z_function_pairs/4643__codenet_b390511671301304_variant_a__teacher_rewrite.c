/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4643
 * Dataset record id: teacher::codenet_b390511671301304_variant_a::grounded_direct_v1
 * sample_id: codenet_b390511671301304_variant_a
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
int reduce_strided_segments(const int *src, int len, int lanes, int step_fast, int step_slow, int threshold, int *lane_sum)
{
    if (src == 0 || lane_sum == 0 || len <= 0 || lanes <= 0 || step_fast <= 0 || step_slow <= 0) {
        return -1;
    }

    for (int l = 0; l < lanes; ++l) {
        lane_sum[l] = 0;
    }

    int adjusted_count = 0;

    for (int l = 0; l < lanes; ++l) {
        int idx = l;
        int use_fast = 1;

        while (idx < len) {
            const int *p = src + idx;
            int v = *p;

            if (v > threshold) {
                lane_sum[l] += v - threshold;
                adjusted_count++;
            } else {
                lane_sum[l] += v;
            }

            if ((lane_sum[l] & 7) == 0) {
                lane_sum[l] -= l;
            }

            if (use_fast) {
                idx += step_fast + (l & 1);
            } else {
                idx += step_slow + ((l + 1) & 1);
            }
            use_fast = !use_fast;
        }
    }

    int total = 0;
    for (int l = 0; l < lanes; ++l) {
        if (lane_sum[l] < 0) {
            lane_sum[l] = 0;
        }
        total += lane_sum[l];
    }

    return total + adjusted_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_segments(const int *src, int len, int lanes, int step_fast, int step_slow, int threshold, int *lane_sum)
{
    if (src == 0 || lane_sum == 0 || len <= 0 || lanes <= 0 || step_fast <= 0 || step_slow <= 0) {
        return -1;
    }

    // lane_sum[l] = 0
    for (int l = 0; l < lanes; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lanes - l));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(lane_sum + l), vz, vl);
        l += (int)vl;
    }

    int adjusted_count = 0;

    for (int l0 = 0; l0 < lanes; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lanes - l0));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vlane = __riscv_vadd_vx_u32m1(vid, (unsigned int)l0, vl);
        vint32m1_t v_lane_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vlane);

        vuint32m1_t idx = vlane;
        vuint32m1_t use_fast = __riscv_vmv_v_x_u32m1(1u, vl);

        vuint32m1_t lane_and1 = __riscv_vand_vx_u32m1(vlane, 1u, vl);
        vuint32m1_t lane_p1_and1 = __riscv_vand_vx_u32m1(__riscv_vadd_vx_u32m1(vlane, 1u, vl), 1u, vl);

        vuint32m1_t inc_fast_u = __riscv_vadd_vx_u32m1(lane_and1, (unsigned int)step_fast, vl);
        vuint32m1_t inc_slow_u = __riscv_vadd_vx_u32m1(lane_p1_and1, (unsigned int)step_slow, vl);

        vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t cnt = __riscv_vmv_v_x_i32m1(0, vl);

        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone_i = __riscv_vmv_v_x_i32m1(1, vl);

        while (1) {
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(idx, (unsigned int)len, vl);
            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                break;
            }

            vuint32m1_t idx_safe = __riscv_vmerge_vvm_u32m1(vzero_u, idx, active, vl);
            vuint32m1_t bindex = __riscv_vsll_vx_u32m1(idx_safe, 2, vl);

            vint32m1_t v = __riscv_vloxei32_v_i32m1((const int32_t *)src, bindex, vl);

            vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(v, threshold, vl);
            vbool32_t adj = __riscv_vmand_mm_b32(active, gt, vl);

            vint32m1_t v_minus_t = __riscv_vsub_vx_i32m1(v, threshold, vl);
            vint32m1_t delta_sel = __riscv_vmerge_vvm_i32m1(v, v_minus_t, gt, vl);
            vint32m1_t delta = __riscv_vmerge_vvm_i32m1(vzero_i, delta_sel, active, vl);
            acc = __riscv_vadd_vv_i32m1(acc, delta, vl);

            vint32m1_t inc_cnt = __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, adj, vl);
            cnt = __riscv_vadd_vv_i32m1(cnt, inc_cnt, vl);

            vint32m1_t acc_and7 = __riscv_vand_vx_i32m1(acc, 7, vl);
            vbool32_t div8 = __riscv_vmseq_vx_i32m1_b32(acc_and7, 0, vl);
            vbool32_t sub_mask = __riscv_vmand_mm_b32(active, div8, vl);
            vint32m1_t acc_sub = __riscv_vsub_vv_i32m1(acc, v_lane_i32, vl);
            acc = __riscv_vmerge_vvm_i32m1(acc, acc_sub, sub_mask, vl);

            vbool32_t mfast = __riscv_vmsne_vx_u32m1_b32(use_fast, 0u, vl);
            vuint32m1_t inc_u = __riscv_vmerge_vvm_u32m1(inc_slow_u, inc_fast_u, mfast, vl);
            vuint32m1_t idx_new = __riscv_vadd_vv_u32m1(idx, inc_u, vl);
            idx = __riscv_vmerge_vvm_u32m1(idx, idx_new, active, vl);

            vuint32m1_t use_x = __riscv_vxor_vx_u32m1(use_fast, 1u, vl);
            use_fast = __riscv_vmerge_vvm_u32m1(use_fast, use_x, active, vl);
        }

        __riscv_vse32_v_i32m1((int32_t *)(lane_sum + l0), acc, vl);

        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(cnt, vzero_i, vl);
        int block_cnt = 0;
        __riscv_vse32_v_i32m1(&block_cnt, red, 1);
        adjusted_count += block_cnt;

        l0 += (int)vl;
    }

    // Clamp lane_sum and compute total.
    size_t vl_sum = __riscv_vsetvl_e32m1((size_t)lanes);
    int vl_sum_i = (int)vl_sum;
    int full_lanes = (lanes / vl_sum_i) * vl_sum_i;

    vint32m1_t vtot = __riscv_vmv_v_x_i32m1(0, vl_sum);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_sum);

    for (int l = 0; l < full_lanes; l += vl_sum_i) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(lane_sum + l), vl_sum);
        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl_sum);
        vint32m1_t vclamp = __riscv_vmerge_vvm_i32m1(v, vzero, neg, vl_sum);
        __riscv_vse32_v_i32m1((int32_t *)(lane_sum + l), vclamp, vl_sum);
        vtot = __riscv_vadd_vv_i32m1(vtot, vclamp, vl_sum);
    }

    int tail_total = 0;
    for (int l = full_lanes; l < lanes; ++l) {
        int v = lane_sum[l];
        if (v < 0) {
            v = 0;
            lane_sum[l] = 0;
        }
        tail_total += v;
    }

    vint32m1_t red_total = __riscv_vredsum_vs_i32m1_i32m1(vtot, vzero, vl_sum);
    int vec_total = 0;
    __riscv_vse32_v_i32m1(&vec_total, red_total, 1);

    int total = vec_total + tail_total;
    return total + adjusted_count;
}
