/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2742
 * Dataset record id: teacher::codenet_654e5f66d73f52ed_variant_a::grounded_direct_v1
 * sample_id: codenet_654e5f66d73f52ed_variant_a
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
int redirect_transition_blocks(int *src_ids,
                               int *dst_ids,
                               const int *block_offsets,
                               const int *block_weights,
                               int block_count,
                               int old_id,
                               int new_id,
                               int stride) {
    if (!src_ids || !dst_ids || !block_offsets || block_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total_updates = 0;
    for (int b = 0; b < block_count; ++b) {
        int begin = block_offsets[b];
        int end = block_offsets[b + 1];
        if (end <= begin) {
            continue;
        }

        int block_updates = 0;
        for (int i = begin; i < end; i += stride) {
            int *s = src_ids + i;
            int *d = dst_ids + i;

            if (*s == old_id) {
                *s = new_id;
                ++block_updates;
            }

            if (*d == old_id) {
                *d = new_id;
                ++block_updates;
            } else if (*d < 0 && *s == new_id) {
                *d = new_id;
                ++block_updates;
            }
        }

        int weight = block_weights ? block_weights[b] : 1;
        total_updates += block_updates * weight;
    }

    return total_updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int redirect_transition_blocks(int *src_ids, int *dst_ids, const int *block_offsets, const int *block_weights, int block_count, int old_id, int new_id, int stride)
{
    if (!src_ids || !dst_ids || !block_offsets || block_count <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total_updates = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int b = 0; b < block_count; ++b) {
        int begin = block_offsets[b];
        int end = block_offsets[b + 1];
        if (end <= begin) {
            continue;
        }

        int count = (end - begin + stride - 1) / stride;
        if (count <= 0) {
            continue;
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        vint32m1_t vupdate = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vnew = __riscv_vmv_v_x_i32m1(new_id, vl);

        for (int idx = 0; idx < count; idx += (int)vl) {
            unsigned int rem = (unsigned int)(count - idx);
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);
            int base_index = begin + idx * stride;

            vint32m1_t vs = __riscv_vlse32_v_i32m1_m(m_active, (const int32_t *)(src_ids + base_index), byte_stride, vl);
            vint32m1_t vd = __riscv_vlse32_v_i32m1_m(m_active, (const int32_t *)(dst_ids + base_index), byte_stride, vl);

            vbool32_t m_s = __riscv_vmseq_vx_i32m1_b32(vs, old_id, vl);
            vbool32_t m_d_old = __riscv_vmseq_vx_i32m1_b32(vd, old_id, vl);
            vbool32_t m_d_neg = __riscv_vmslt_vx_i32m1_b32(vd, 0, vl);

            vbool32_t m_s_active = __riscv_vmand_mm_b32(m_active, m_s, vl);
            vbool32_t m_d_old_active = __riscv_vmand_mm_b32(m_active, m_d_old, vl);

            vint32m1_t vs_new = __riscv_vmerge_vvm_i32m1(vs, vnew, m_s_active, vl);
            vint32m1_t vd_new = __riscv_vmerge_vvm_i32m1(vd, vnew, m_d_old_active, vl);

            vbool32_t m_s_new = __riscv_vmand_mm_b32(m_active, __riscv_vmseq_vx_i32m1_b32(vs_new, new_id, vl), vl);
            vbool32_t m_fill = __riscv_vmand_mm_b32(m_active, __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_d_old, vl), __riscv_vmand_mm_b32(m_d_neg, m_s_new, vl), vl), vl);
            vd_new = __riscv_vmerge_vvm_i32m1(vd_new, vnew, m_fill, vl);

            __riscv_vsse32_v_i32m1_m(m_active, (int32_t *)(src_ids + base_index), byte_stride, vs_new, vl);
            __riscv_vsse32_v_i32m1_m(m_active, (int32_t *)(dst_ids + base_index), byte_stride, vd_new, vl);

            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m_s_active, vcnt, vone, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m_d_old_active, vcnt, vone, vl);
            vcnt = __riscv_vadd_vv_i32m1_m(m_fill, vcnt, vone, vl);

            vupdate = __riscv_vadd_vv_i32m1(vupdate, vcnt, vl);
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vblock_sum = __riscv_vredsum_vs_i32m1_i32m1(vupdate, vzero, vl);
        int block_updates = __riscv_vmv_x_s_i32m1_i32(vblock_sum);

        int weight = block_weights ? block_weights[b] : 1;
        total_updates += block_updates * weight;
    }

    return total_updates;
}
