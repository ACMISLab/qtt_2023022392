/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6769
 * Dataset record id: teacher::codenet_46401a286d6e683b_variant_a::grounded_direct_v1
 * sample_id: codenet_46401a286d6e683b_variant_a
 * split: val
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
int scan_state_stride_score(const int *current_states, int state_count, int stride,
                            const unsigned char *accept_mask, const int *state_weight,
                            int table_size, int *reduction_out) {
    if (state_count <= 0 || table_size <= 0) {
        if (reduction_out) {
            *reduction_out = 0;
        }
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int reduction = 0;
    int accepted_index = -1;

    for (int i = 0; i < state_count; i += stride) {
        int s = current_states[i];
        if (s >= 0 && s < table_size) {
            reduction += state_weight[s];

            if (accept_mask[s]) {
                if (accepted_index < 0) {
                    accepted_index = i;
                } else {
                    reduction -= state_weight[s] / 2;
                }
            } else if (i + stride < state_count && current_states[i + stride] == s) {
                reduction += 1;
            }
        } else {
            reduction -= 2;
        }
    }

    if (reduction_out) {
        *reduction_out = reduction;
    }
    return accepted_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_state_stride_score(const int *current_states, int state_count, int stride,
                            const unsigned char *accept_mask, const int *state_weight,
                            int table_size, int *reduction_out)
{
    if (state_count <= 0 || table_size <= 0) {
        if (reduction_out) {
            *reduction_out = 0;
        }
        return -1;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int reduction = 0;
    int accepted_index = -1;

    const int count = (state_count + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        const int *base = current_states + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vs, table_size, vl);
        vbool32_t m_in = __riscv_vmand_mm_b32(m_ge0, m_lt, vl);

        vuint32m1_t idx_u = __riscv_vreinterpret_v_i32m1_u32m1(vs);
        vuint32m1_t woff = __riscv_vmul_vx_u32m1(idx_u, 4u, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vw = __riscv_vluxei32_v_i32m1_m(m_in, (const int32_t *)state_weight, woff, vl);

        vint32m1_t vsumv = __riscv_vredsum_vs_i32m1_i32m1_m(m_in, vw, vzero, vl);
        int sum_w = __riscv_vmv_x_s_i32m1_i32(vsumv);

        unsigned long in_cnt = __riscv_vcpop_m_b32(m_in, vl);
        reduction += sum_w - 2 * ((int)vl - (int)in_cnt);

        size_t vl8 = __riscv_vsetvl_e8mf4(vl);
        vuint8mf4_t vacc = __riscv_vluxei32_v_u8mf4_m(m_in, (const uint8_t *)accept_mask, idx_u, vl8);
        vbool32_t m_acc = __riscv_vmsne_vx_u8mf4_b32(vacc, 0, vl8);

        __riscv_vsetvl_e32m1(vl);
        vbool32_t m_acc_in = __riscv_vmand_mm_b32(m_in, m_acc, vl);

        if (__riscv_vcpop_m_b32(m_acc_in, vl) != 0) {
            vint32m1_t vdiv2 = __riscv_vdiv_vx_i32m1(vw, 2, vl);
            vint32m1_t div2sumv = __riscv_vredsum_vs_i32m1_i32m1_m(m_acc_in, vdiv2, vzero, vl);
            int sum_div2 = __riscv_vmv_x_s_i32m1_i32(div2sumv);

            if (accepted_index >= 0) {
                reduction -= sum_div2;
            } else {
                long first = __riscv_vfirst_m_b32(m_acc_in, vl);
                if (first >= 0) {
                    accepted_index = (k + (int)first) * stride;
                    vint32m1_t tmp = __riscv_vslidedown_vx_i32m1(vdiv2, (size_t)first, vl);
                    int div2_first = __riscv_vmv_x_s_i32m1_i32(tmp);
                    reduction -= (sum_div2 - div2_first);
                }
            }
        }

        if (vl > 1) {
            vint32m1_t vs_next = __riscv_vslidedown_vx_i32m1(vs, 1, vl);
            vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(vs, vs_next, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t m_not_last = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)(vl - 1), vl);
            vbool32_t m_noacc = __riscv_vmnot_m_b32(m_acc, vl);

            vbool32_t m_dup = __riscv_vmand_mm_b32(m_not_last, __riscv_vmand_mm_b32(m_eq, __riscv_vmand_mm_b32(m_in, m_noacc, vl), vl), vl);
            unsigned long dup_cnt = __riscv_vcpop_m_b32(m_dup, vl);
            reduction += (int)dup_cnt;

            if (k + (int)vl < count) {
                int idx_last = (k + (int)vl - 1) * stride;
                int s_last = current_states[idx_last];
                if (s_last >= 0 && s_last < table_size) {
                    if (!accept_mask[s_last]) {
                        if (idx_last + stride < state_count && current_states[idx_last + stride] == s_last) {
                            reduction += 1;
                        }
                    }
                }
            }
        }

        k += (int)vl;
    }

    if (reduction_out) {
        *reduction_out = reduction;
    }
    return accepted_index;
}
