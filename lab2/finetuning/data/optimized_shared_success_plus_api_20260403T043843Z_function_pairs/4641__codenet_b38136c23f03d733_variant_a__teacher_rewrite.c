/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4641
 * Dataset record id: teacher::codenet_b38136c23f03d733_variant_a::grounded_direct_v1
 * sample_id: codenet_b38136c23f03d733_variant_a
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
int count_balanced_monotone_splits(const int *values, int n, int stride, int *best_trial, int *best_diff) {
    if (!values || !best_trial || !best_diff || n <= 0 || n > 20 || stride <= 0) {
        return -1;
    }

    int limit = 1 << n;
    int valid_count = 0;
    long long min_gap = 9223372036854775807LL;
    int best_mask_local = -1;

    for (int trial = 0; trial < limit; ++trial) {
        int left_top = 0, right_top = 0;
        int has_left = 0, has_right = 0;
        long long left_sum = 0, right_sum = 0;
        int ok = 1;

        for (int i = 0; i < n; ++i) {
            int v = values[i * stride];
            if ((trial >> i) & 1) {
                if (has_left && v < left_top) {
                    ok = 0;
                    break;
                }
                left_top = v;
                has_left = 1;
                left_sum += v;
            } else {
                if (has_right && v < right_top) {
                    ok = 0;
                    break;
                }
                right_top = v;
                has_right = 1;
                right_sum += v;
            }
        }

        if (!ok) {
            continue;
        }

        valid_count++;
        long long gap = left_sum - right_sum;
        if (gap < 0) {
            gap = -gap;
        }

        if (gap < min_gap || (gap == min_gap && (best_mask_local < 0 || trial < best_mask_local))) {
            min_gap = gap;
            best_mask_local = trial;
        }
    }

    if (valid_count == 0) {
        *best_trial = -1;
        *best_diff = -1;
        return 0;
    }

    *best_trial = best_mask_local;
    *best_diff = (min_gap > 2147483647LL) ? 2147483647 : (int)min_gap;
    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_balanced_monotone_splits(const int *values, int n, int stride, int *best_trial, int *best_diff)
{
    if (!values || !best_trial || !best_diff || n <= 0 || n > 20 || stride <= 0) {
        return -1;
    }

    int vals[20];
    for (int i = 0; i < n; ++i) {
        vals[i] = values[i * stride];
    }

    unsigned int limit = 1u << (unsigned int)n;
    int valid_count = 0;
    long min_gap = 9223372036854775807L;
    int best_mask_local = -1;

    for (unsigned int base = 0; base < limit; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - base));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vtrial = __riscv_vadd_vx_u32m1(vid, base, vl);

        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t mask_ok = __riscv_vmseq_vx_i32m1_b32(vzero32, 0, vl);

        vbool32_t has_left = __riscv_vmsne_vx_i32m1_b32(vzero32, 0, vl);
        vbool32_t has_right = has_left;

        vint32m1_t left_top = vzero32;
        vint32m1_t right_top = vzero32;

        vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t left_sum = vzero64;
        vint64m2_t right_sum = vzero64;

        for (int i = 0; i < n; ++i) {
            vuint32m1_t vbit = __riscv_vsrl_vx_u32m1(vtrial, (unsigned int)i, vl);
            vbit = __riscv_vand_vx_u32m1(vbit, 1u, vl);

            vbool32_t sel_left = __riscv_vmsne_vx_u32m1_b32(vbit, 0u, vl);
            vbool32_t sel_right = __riscv_vmseq_vx_u32m1_b32(vbit, 0u, vl);

            vbool32_t mask_left = __riscv_vmand_mm_b32(mask_ok, sel_left, vl);
            vbool32_t mask_right = __riscv_vmand_mm_b32(mask_ok, sel_right, vl);

            vbool32_t viol_left = __riscv_vmand_mm_b32(mask_left, has_left, vl);
            vbool32_t viol_right = __riscv_vmand_mm_b32(mask_right, has_right, vl);

            vbool32_t top_gt_v;
            top_gt_v = __riscv_vmsgt_vx_i32m1_b32(left_top, vals[i], vl);
            viol_left = __riscv_vmand_mm_b32(viol_left, top_gt_v, vl);

            top_gt_v = __riscv_vmsgt_vx_i32m1_b32(right_top, vals[i], vl);
            viol_right = __riscv_vmand_mm_b32(viol_right, top_gt_v, vl);

            vbool32_t viol = __riscv_vmor_mm_b32(viol_left, viol_right, vl);
            mask_ok = __riscv_vmand_mm_b32(mask_ok, __riscv_vmnot_m_b32(viol, vl), vl);

            vbool32_t upd_left = __riscv_vmand_mm_b32(mask_ok, sel_left, vl);
            vbool32_t upd_right = __riscv_vmand_mm_b32(mask_ok, sel_right, vl);

            vint32m1_t vval32 = __riscv_vmv_v_x_i32m1(vals[i], vl);
            left_top = __riscv_vmerge_vvm_i32m1(left_top, vval32, upd_left, vl);
            right_top = __riscv_vmerge_vvm_i32m1(right_top, vval32, upd_right, vl);

            has_left = __riscv_vmor_mm_b32(has_left, upd_left, vl);
            has_right = __riscv_vmor_mm_b32(has_right, upd_right, vl);

            vint64m2_t vval64 = __riscv_vmv_v_x_i64m2((long)vals[i], vl);

            vint64m2_t left_sum_new = __riscv_vadd_vv_i64m2(left_sum, vval64, vl);
            left_sum = __riscv_vmerge_vvm_i64m2(left_sum, left_sum_new, upd_left, vl);

            vint64m2_t right_sum_new = __riscv_vadd_vv_i64m2(right_sum, vval64, vl);
            right_sum = __riscv_vmerge_vvm_i64m2(right_sum, right_sum_new, upd_right, vl);
        }

        unsigned long valid_here = __riscv_vcpop_m_b32(mask_ok, vl);
        valid_count += (int)valid_here;

        if (valid_here) {
            vint64m2_t diff = __riscv_vsub_vv_i64m2(left_sum, right_sum, vl);
            vbool32_t neg = __riscv_vmslt_vx_i64m2_b32(diff, 0L, vl);
            vint64m2_t diff_neg = __riscv_vsub_vv_i64m2(vzero64, diff, vl);
            vint64m2_t gap = __riscv_vmerge_vvm_i64m2(diff, diff_neg, neg, vl);

            vint64m2_t vhuge = __riscv_vmv_v_x_i64m2(9223372036854775807L, vl);
            gap = __riscv_vmerge_vvm_i64m2(vhuge, gap, mask_ok, vl);

            vint64m1_t vinit = __riscv_vmv_v_x_i64m1(9223372036854775807L, 1);
            vint64m1_t vmin_gap = __riscv_vredmin_vs_i64m2_i64m1(gap, vinit, vl);
            long min_gap_chunk = 0;
            __riscv_vse64_v_i64m1(&min_gap_chunk, vmin_gap, 1);

            vbool32_t eq_min = __riscv_vmseq_vx_i64m2_b32(gap, min_gap_chunk, vl);
            eq_min = __riscv_vmand_mm_b32(mask_ok, eq_min, vl);

            vuint32m1_t vbig = __riscv_vmv_v_x_u32m1(0xffffffffu, vl);
            vuint32m1_t vtrial_sel = __riscv_vmerge_vvm_u32m1(vbig, vtrial, eq_min, vl);
            vuint32m1_t vmin_trial = __riscv_vredminu_vs_u32m1_u32m1(vtrial_sel, vbig, vl);
            unsigned int best_trial_chunk = 0xffffffffu;
            __riscv_vse32_v_u32m1(&best_trial_chunk, vmin_trial, 1);

            if (min_gap_chunk < min_gap ||
                (min_gap_chunk == min_gap && (best_mask_local < 0 || (int)best_trial_chunk < best_mask_local))) {
                min_gap = min_gap_chunk;
                best_mask_local = (int)best_trial_chunk;
            }
        }

        base += (unsigned int)vl;
    }

    if (valid_count == 0) {
        *best_trial = -1;
        *best_diff = -1;
        return 0;
    }

    *best_trial = best_mask_local;
    *best_diff = (min_gap > 2147483647L) ? 2147483647 : (int)min_gap;
    return valid_count;
}
