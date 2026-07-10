/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4318
 * Dataset record id: teacher::codenet_a559a0ae49687eb3_variant_a::grounded_direct_v1
 * sample_id: codenet_a559a0ae49687eb3_variant_a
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
int search_style_stride_reduce(const int *arr, int len, int start, int step, int picks, int target, int *picked_indices) {
    if (arr == 0 || picked_indices == 0 || len <= 0 || step <= 0 || picks <= 0) {
        return 0;
    }

    int remaining = picks;
    int write_pos = 0;
    int last = start - step;
    int running_sum = 0;
    int best_sum = 0;
    int best_gap = 0x7fffffff;

    while (remaining > 0) {
        int chosen = -1;
        int local_gap = 0x7fffffff;

        for (int i = last + step; i < len; i += step) {
            int candidate_sum = running_sum + arr[i];
            int gap = candidate_sum - target;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap < local_gap) {
                local_gap = gap;
                chosen = i;
            } else if (gap == local_gap && chosen >= 0 && arr[i] < arr[chosen]) {
                chosen = i;
            }
        }

        if (chosen < 0) {
            break;
        }

        picked_indices[write_pos++] = chosen;
        running_sum += arr[chosen];
        last = chosen;
        remaining--;

        if (local_gap < best_gap) {
            best_gap = local_gap;
            best_sum = running_sum;
        }

        if (best_gap == 0) {
            break;
        }
    }

    for (int i = write_pos; i < picks; ++i) {
        picked_indices[i] = -1;
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search_style_stride_reduce(const int *arr, int len, int start, int step, int picks, int target, int *picked_indices)
{
    if (arr == 0 || picked_indices == 0 || len <= 0 || step <= 0 || picks <= 0) {
        return 0;
    }

    int remaining = picks;
    int write_pos = 0;
    int last = start - step;
    int running_sum = 0;
    int best_sum = 0;
    int best_gap = 0x7fffffff;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    while (remaining > 0) {
        int first = last + step;
        if (first >= len) {
            break;
        }

        int count = ((len - 1 - first) / step) + 1;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        const int32_t iv_max = 0x7fffffff;
        vint32m1_t vbest_gap = __riscv_vmv_v_x_i32m1(iv_max, vlmax);
        vint32m1_t vbest_val = __riscv_vmv_v_x_i32m1(iv_max, vlmax);
        const uint32_t uv_max = 0x7fffffffU;
        vuint32m1_t vbest_idx = __riscv_vmv_v_x_u32m1(uv_max, vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int off = 0; off < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - off));
            int base_idx = first + off * step;
            vint32m1_t vval = __riscv_vlse32_v_i32m1(arr + base_idx, byte_stride, vl);

            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vval, running_sum, vl);
            vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vsum, target, vl);
            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
            vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vneg, vdiff, vl);
            vint32m1_t vgap = __riscv_vadd_vv_i32m1_m(m_neg, vdiff, vdelta, vl);

            vuint32m1_t voff = __riscv_vid_v_u32m1(vl);
            voff = __riscv_vmul_vx_u32m1(voff, (uint32_t)step, vl);
            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(voff, (uint32_t)base_idx, vl);

            vbool32_t m_lt_gap = __riscv_vmslt_vv_i32m1_b32(vgap, vbest_gap, vl);
            vbool32_t m_eq_gap = __riscv_vmseq_vv_i32m1_b32(vgap, vbest_gap, vl);
            vbool32_t m_lt_val = __riscv_vmslt_vv_i32m1_b32(vval, vbest_val, vl);
            vbool32_t m_eq_and_lt = __riscv_vmand_mm_b32(m_eq_gap, m_lt_val, vl);
            vbool32_t m_upd = __riscv_vmor_mm_b32(m_lt_gap, m_eq_and_lt, vl);

            vint32m1_t dgap = __riscv_vsub_vv_i32m1(vgap, vbest_gap, vl);
            vbest_gap = __riscv_vadd_vv_i32m1_m(m_upd, vbest_gap, dgap, vl);
            vint32m1_t dval = __riscv_vsub_vv_i32m1(vval, vbest_val, vl);
            vbest_val = __riscv_vadd_vv_i32m1_m(m_upd, vbest_val, dval, vl);
            vuint32m1_t didx = __riscv_vsub_vv_u32m1(vidx, vbest_idx, vl);
            vbest_idx = __riscv_vadd_vv_u32m1_m(m_upd, vbest_idx, didx, vl);

            off += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(iv_max, vlmax);
        vint32m1_t vmin_gap = __riscv_vredmin_vs_i32m1_i32m1(vbest_gap, vinit, vlmax);
        int32_t local_gap32 = 0;
        __riscv_vse32_v_i32m1(&local_gap32, vmin_gap, 1);
        int local_gap = (int)local_gap32;

        vbool32_t m_gap = __riscv_vmseq_vx_i32m1_b32(vbest_gap, local_gap, vlmax);
        vint32m1_t vmasked_val = vinit;
        vint32m1_t dmasked_val = __riscv_vsub_vv_i32m1(vbest_val, vmasked_val, vlmax);
        vmasked_val = __riscv_vadd_vv_i32m1_m(m_gap, vmasked_val, dmasked_val, vlmax);
        vint32m1_t vmin_val = __riscv_vredmin_vs_i32m1_i32m1(vmasked_val, vinit, vlmax);
        int32_t min_val32 = 0;
        __riscv_vse32_v_i32m1(&min_val32, vmin_val, 1);
        int min_val = (int)min_val32;

        vbool32_t m_val = __riscv_vmseq_vx_i32m1_b32(vbest_val, min_val, vlmax);
        vbool32_t m_both = __riscv_vmand_mm_b32(m_gap, m_val, vlmax);
        vuint32m1_t uvinit = __riscv_vmv_v_x_u32m1(uv_max, vlmax);
        vuint32m1_t vmasked_idx = uvinit;
        vuint32m1_t dmasked_idx = __riscv_vsub_vv_u32m1(vbest_idx, vmasked_idx, vlmax);
        vmasked_idx = __riscv_vadd_vv_u32m1_m(m_both, vmasked_idx, dmasked_idx, vlmax);
        vuint32m1_t vmin_idx = __riscv_vredminu_vs_u32m1_u32m1(vmasked_idx, uvinit, vlmax);
        uint32_t chosen32 = 0;
        __riscv_vse32_v_u32m1(&chosen32, vmin_idx, 1);
        int chosen = (int)chosen32;

        if (chosen == (int)iv_max) {
            break;
        }

        picked_indices[write_pos++] = chosen;
        int chosen_val = arr[chosen];
        running_sum += chosen_val;
        last = chosen;
        remaining--;

        if (local_gap < best_gap) {
            best_gap = local_gap;
            best_sum = running_sum;
        }

        if (best_gap == 0) {
            break;
        }
    }

    for (int i = write_pos; i < picks; ++i) {
        picked_indices[i] = -1;
    }

    return best_sum;
}
