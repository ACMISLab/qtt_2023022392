/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3252
 * Dataset record id: teacher::codenet_7aff26282a96bb67_variant_a::grounded_direct_v1
 * sample_id: codenet_7aff26282a96bb67_variant_a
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
int stride_budget_select(const int *cost, const int *value, int n, int min_index, int stride, int budget, int *chosen) {
    if (!cost || !value || !chosen || n <= 0 || budget <= 0) {
        return 0;
    }

    if (min_index < 0) {
        min_index = 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ++i) {
        chosen[i] = 0;
    }

    int total_value = 0;

    for (int round = 0; round < n && budget > 0; ++round) {
        int base = min_index + (round % stride);
        if (base >= n) {
            break;
        }

        int best_idx = -1;
        int best_value = 0;
        int best_cost = 0;

        for (int i = base; i < n; i += stride) {
            int c = *(cost + i);
            int v = *(value + i);

            if (chosen[i] == 0 && c > 0 && budget - c >= 0) {
                if (best_idx < 0 || v > best_value || (v == best_value && c < best_cost)) {
                    best_idx = i;
                    best_value = v;
                    best_cost = c;
                }
            }
        }

        if (best_idx < 0) {
            continue;
        }

        chosen[best_idx] = 1;
        budget -= *(cost + best_idx);
        total_value += *(value + best_idx);
    }

    return total_value;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_budget_select(const int *cost, const int *value, int n, int min_index, int stride, int budget, int *chosen)
{
    if (!cost || !value || !chosen || n <= 0 || budget <= 0) {
        return 0;
    }

    if (min_index < 0) {
        min_index = 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(chosen + i), vz, vl);
        i += (int)vl;
    }

    int total_value = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int round = 0; round < n && budget > 0; ++round) {
        int base = min_index + (round % stride);
        if (base >= n) {
            break;
        }

        int count = ((n - 1) - base) / stride + 1;

        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        vuint32m1_t v_best_idx = __riscv_vmv_v_x_u32m1(UINT32_MAX, vl);
        vint32m1_t v_best_val = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_best_cost = __riscv_vmv_v_x_i32m1(0, vl);

        for (int processed = 0; processed < count; processed += (int)vl) {
            int idx0 = base + processed * stride;
            int remaining = count - processed;

            vbool32_t m_in = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);

            vint32m1_t v_cost = __riscv_vlse32_v_i32m1_m(m_in, cost + idx0, byte_stride, vl);
            vint32m1_t v_val = __riscv_vlse32_v_i32m1_m(m_in, value + idx0, byte_stride, vl);
            vint32m1_t v_ch = __riscv_vlse32_v_i32m1_m(m_in, chosen + idx0, byte_stride, vl);

            vuint32m1_t v_idx = __riscv_vadd_vx_u32m1(
                __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl), (uint32_t)idx0, vl);

            vbool32_t m_elig = __riscv_vmseq_vx_i32m1_b32(v_ch, 0, vl);
            m_elig = __riscv_vmand_mm_b32(m_elig, __riscv_vmsgt_vx_i32m1_b32(v_cost, 0, vl), vl);
            m_elig =
                __riscv_vmand_mm_b32(m_elig, __riscv_vmsle_vx_i32m1_b32(v_cost, budget, vl), vl);
            m_elig = __riscv_vmand_mm_b32(m_elig, m_in, vl);

            vbool32_t m_no_best = __riscv_vmseq_vx_u32m1_b32(v_best_idx, UINT32_MAX, vl);
            vbool32_t m_has_best = __riscv_vmnot_m_b32(m_no_best, vl);

            vbool32_t m_val_gt = __riscv_vmsgt_vv_i32m1_b32(v_val, v_best_val, vl);
            vbool32_t m_val_eq = __riscv_vmseq_vv_i32m1_b32(v_val, v_best_val, vl);
            vbool32_t m_cost_lt = __riscv_vmslt_vv_i32m1_b32(v_cost, v_best_cost, vl);

            vbool32_t m_tie = __riscv_vmand_mm_b32(m_val_eq, m_cost_lt, vl);
            vbool32_t m_better = __riscv_vmor_mm_b32(m_val_gt, m_tie, vl);
            m_better = __riscv_vmand_mm_b32(m_better, m_has_best, vl);
            m_better = __riscv_vmand_mm_b32(m_better, m_elig, vl);

            vbool32_t m_first = __riscv_vmand_mm_b32(m_no_best, m_elig, vl);
            vbool32_t m_update = __riscv_vmor_mm_b32(m_first, m_better, vl);

            v_best_val = __riscv_vmerge_vvm_i32m1(v_best_val, v_val, m_update, vl);
            v_best_cost = __riscv_vmerge_vvm_i32m1(v_best_cost, v_cost, m_update, vl);
            v_best_idx = __riscv_vmerge_vvm_u32m1(v_best_idx, v_idx, m_update, vl);
        }

        vbool32_t m_valid = __riscv_vmsne_vx_u32m1_b32(v_best_idx, UINT32_MAX, vl);
        if (__riscv_vcpop_m_b32(m_valid, vl) == 0) {
            continue;
        }

        vint32m1_t v_intmin = __riscv_vmv_v_x_i32m1(INT32_MIN, vl);
        vint32m1_t v_intmax = __riscv_vmv_v_x_i32m1(INT32_MAX, vl);

        vint32m1_t v_val_mask = __riscv_vmerge_vvm_i32m1(v_intmin, v_best_val, m_valid, vl);
        vint32m1_t v_redmax = __riscv_vredmax_vs_i32m1_i32m1(v_val_mask, v_intmin, vl);
        int best_val = __riscv_vmv_x_s_i32m1_i32(v_redmax);

        vbool32_t m_is_max =
            __riscv_vmand_mm_b32(m_valid, __riscv_vmseq_vx_i32m1_b32(v_best_val, best_val, vl), vl);

        vint32m1_t v_cost_mask = __riscv_vmerge_vvm_i32m1(v_intmax, v_best_cost, m_is_max, vl);
        vint32m1_t v_redmin_cost = __riscv_vredmin_vs_i32m1_i32m1(v_cost_mask, v_intmax, vl);
        int best_cost = __riscv_vmv_x_s_i32m1_i32(v_redmin_cost);

        vbool32_t m_is_best =
            __riscv_vmand_mm_b32(m_is_max, __riscv_vmseq_vx_i32m1_b32(v_best_cost, best_cost, vl), vl);

        vuint32m1_t v_u32max = __riscv_vmv_v_x_u32m1(UINT32_MAX, vl);
        vuint32m1_t v_idx_mask = __riscv_vmerge_vvm_u32m1(v_u32max, v_best_idx, m_is_best, vl);
        vuint32m1_t v_redmin_idx = __riscv_vredminu_vs_u32m1_u32m1(v_idx_mask, v_u32max, vl);
        int best_idx = (int)__riscv_vmv_x_s_u32m1_u32(v_redmin_idx);

        chosen[best_idx] = 1;
        budget -= cost[best_idx];
        total_value += value[best_idx];
    }

    return total_value;
}
