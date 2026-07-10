/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6465
 * Dataset record id: teacher::codenet_15b66c8506443629_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_15b66c8506443629_variant_a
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
int select_stride_triplet(const int *data, int n, int stride, int limit, int *chosen_idx) {
    if (!data || !chosen_idx || n <= 0 || stride <= 0) {
        return -1;
    }

    int best_sum = -1;
    chosen_idx[0] = -1;
    chosen_idx[1] = -1;
    chosen_idx[2] = -1;

    for (int i = 0; i < n; i += stride) {
        int first = data[i];
        if (first > limit) {
            continue;
        }

        for (int j = i + stride; j < n; j += stride) {
            int partial = first + data[j];
            if (partial > limit) {
                continue;
            }

            for (int k = j + stride; k < n; k += stride) {
                int total = partial + data[k];
                if (total > limit) {
                    continue;
                }

                if (total > best_sum) {
                    best_sum = total;
                    chosen_idx[0] = i;
                    chosen_idx[1] = j;
                    chosen_idx[2] = k;
                    if (best_sum == limit) {
                        return best_sum;
                    }
                }
            }
        }
    }

    return best_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_stride_triplet(const int *data, int n, int stride, int limit, int *chosen_idx)
{
    if (!data || !chosen_idx || n <= 0 || stride <= 0) {
        return -1;
    }

    int best_sum = -1;
    chosen_idx[0] = -1;
    chosen_idx[1] = -1;
    chosen_idx[2] = -1;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int first = data[i];
        if (first > limit) {
            continue;
        }

        for (int j = i + stride; j < n; j += stride) {
            int partial = first + data[j];
            if (partial > limit) {
                continue;
            }

            int k0 = j + stride;
            if (k0 >= n) {
                continue;
            }

            int k_count = (n - k0 + stride - 1) / stride;
            size_t vl = __riscv_vsetvl_e32m4((size_t)k_count);
            vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
            vint32m4_t vbest_total = __riscv_vmv_v_x_i32m4(-1, vl);
            vuint32m4_t vbest_idx = __riscv_vmv_v_x_u32m4(0xffffffffu, vl);

            for (int base_rank = 0; base_rank < k_count; base_rank += (int)vl) {
                vuint32m4_t vrank = __riscv_vadd_vx_u32m4(vid, (uint32_t)base_rank, vl);
                vbool8_t m_active = __riscv_vmsltu_vx_u32m4_b8(vrank, (uint32_t)k_count, vl);

                const int32_t *base_ptr = (const int32_t *)(data + k0 + (ptrdiff_t)base_rank * (ptrdiff_t)stride);
                vint32m4_t vk = __riscv_vlse32_v_i32m4_m(m_active, base_ptr, byte_stride, vl);
                vint32m4_t vtotal = __riscv_vadd_vx_i32m4(vk, partial, vl);

                vbool8_t m_lt_lim = __riscv_vmslt_vx_i32m4_b8(vtotal, limit, vl);
                vbool8_t m_eq_lim = __riscv_vmseq_vx_i32m4_b8(vtotal, limit, vl);
                vbool8_t m_le_lim = __riscv_vmor_mm_b8(m_lt_lim, m_eq_lim, vl);
                vbool8_t m_cand = __riscv_vmand_mm_b8(m_active, m_le_lim, vl);

                vuint32m4_t vidx = __riscv_vadd_vx_u32m4(__riscv_vmul_vx_u32m4(vrank, (uint32_t)stride, vl), (uint32_t)k0, vl);

                vbool8_t m_gt = __riscv_vmslt_vv_i32m4_b8(vbest_total, vtotal, vl);
                vbool8_t m_eq = __riscv_vmseq_vv_i32m4_b8(vtotal, vbest_total, vl);
                vbool8_t m_idx_lt = __riscv_vmsltu_vv_u32m4_b8(vidx, vbest_idx, vl);
                vbool8_t m_tie = __riscv_vmand_mm_b8(m_eq, m_idx_lt, vl);
                vbool8_t m_upd = __riscv_vmor_mm_b8(m_gt, m_tie, vl);
                m_upd = __riscv_vmand_mm_b8(m_upd, m_cand, vl);

                vbest_total = __riscv_vmerge_vvm_i32m4(vbest_total, vtotal, m_upd, vl);
                vbest_idx = __riscv_vmerge_vvm_u32m4(vbest_idx, vidx, m_upd, vl);
            }

            vint32m1_t vmaxv = __riscv_vredmax_vs_i32m4_i32m1(vbest_total, __riscv_vmv_v_x_i32m1(-1, 1), vl);
            int best_local = __riscv_vmv_x_s_i32m1_i32(vmaxv);
            if (best_local > best_sum) {
                vbool8_t m_is_max = __riscv_vmseq_vx_i32m4_b8(vbest_total, best_local, vl);
                vbool8_t m_not_max = __riscv_vmnot_m_b8(m_is_max, vl);
                vuint32m4_t vidx_masked = __riscv_vmerge_vxm_u32m4(vbest_idx, 0xffffffffu, m_not_max, vl);
                vuint32m1_t vminidxv = __riscv_vredminu_vs_u32m4_u32m1(vidx_masked, __riscv_vmv_v_x_u32m1(0xffffffffu, 1), vl);
                int k_best = (int)__riscv_vmv_x_s_u32m1_u32(vminidxv);

                best_sum = best_local;
                chosen_idx[0] = i;
                chosen_idx[1] = j;
                chosen_idx[2] = k_best;
                if (best_sum == limit) {
                    return best_sum;
                }
            }
        }
    }

    return best_sum;
}
