/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2037
 * Dataset record id: teacher::codenet_497752d9f6fb2744_variant_a::grounded_direct_v1
 * sample_id: codenet_497752d9f6fb2744_variant_a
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
int collect_strided_nonconflict(const int *values, int length, int stride, int threshold,
                               unsigned char *occupied, int occupied_len,
                               int *selected_indices, int max_selected, int *total_score) {
    if (values == 0 || occupied == 0 || selected_indices == 0 || total_score == 0) {
        return 0;
    }
    if (length <= 0 || stride <= 0 || occupied_len <= 0 || max_selected <= 0) {
        *total_score = 0;
        return 0;
    }

    int selected = 0;
    int score = 0;

    for (int i = 0; i < length; i += stride) {
        const int *curr = values + i;
        int v = *curr;
        if (v < threshold) {
            continue;
        }

        int slot = v % occupied_len;
        if (slot < 0) {
            slot += occupied_len;
        }

        unsigned char *flag = occupied + slot;
        if (*flag) {
            if ((v & 1) != 0 && score > 0) {
                score -= 1;
            }
            continue;
        }

        *flag = 1;
        selected_indices[selected] = i;
        score += v;
        selected += 1;

        if (selected >= max_selected) {
            break;
        }
    }

    for (int k = 0; k < selected; ++k) {
        int idx = selected_indices[k];
        int next = idx + stride;
        if (next < length) {
            int diff = values[next] - values[idx];
            if (diff > 0) {
                score += diff;
            }
        }
    }

    *total_score = score;
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_nonconflict(const int *values, int length, int stride, int threshold, unsigned char *occupied, int occupied_len, int *selected_indices, int max_selected, int *total_score)
{
    if (values == 0 || occupied == 0 || selected_indices == 0 || total_score == 0) {
        return 0;
    }
    if (length <= 0 || stride <= 0 || occupied_len <= 0 || max_selected <= 0) {
        *total_score = 0;
        return 0;
    }

    int selected = 0;
    int score = 0;

    for (int i = 0; i < length; i += stride) {
        int v = values[i];
        if (v < threshold) {
            continue;
        }

        int slot = v % occupied_len;
        if (slot < 0) {
            slot += occupied_len;
        }

        unsigned char *flag = occupied + slot;
        if (*flag) {
            if ((v & 1) != 0 && score > 0) {
                score -= 1;
            }
            continue;
        }

        *flag = 1;
        selected_indices[selected] = i;
        score += v;
        selected += 1;

        if (selected >= max_selected) {
            break;
        }
    }

    if (selected > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)selected);
        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0, vlmax);
        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum = vzero_i;
        int chunk = (int)vlmax;
        int vec_end = selected - (selected % chunk);

        for (int k = 0; k < vec_end; k += chunk) {
            vuint32m1_t vidx =
                __riscv_vle32_v_u32m1((const uint32_t *)(selected_indices + k), vlmax);
            vuint32m1_t vidx_next = __riscv_vadd_vx_u32m1(vidx, (uint32_t)stride, vlmax);
            vbool32_t mask_in_range =
                __riscv_vmsltu_vx_u32m1_b32(vidx_next, (uint32_t)length, vlmax);

            vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx, 2, vlmax);
            vuint32m1_t voff_next = __riscv_vsll_vx_u32m1(vidx_next, 2, vlmax);
            voff_next = __riscv_vmerge_vvm_u32m1(vzero_u, voff_next, mask_in_range, vlmax);

            vint32m1_t vcurr = __riscv_vluxei32_v_i32m1((const int32_t *)values, voff, vlmax);
            vint32m1_t vnext = __riscv_vluxei32_v_i32m1((const int32_t *)values, voff_next, vlmax);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vnext, vcurr, vlmax);

            vbool32_t mask_pos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vlmax);
            vbool32_t mask_add = __riscv_vmand_mm_b32(mask_pos, mask_in_range, vlmax);
            vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero_i, vdiff, mask_add, vlmax);
            vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vlmax);
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero_i, vlmax);
        score += __riscv_vmv_x_s_i32m1_i32(vred);

        for (int k = vec_end; k < selected; ++k) {
            int idx = selected_indices[k];
            int next = idx + stride;
            if (next < length) {
                int diff = values[next] - values[idx];
                if (diff > 0) {
                    score += diff;
                }
            }
        }
    }

    *total_score = score;
    return selected;
}
