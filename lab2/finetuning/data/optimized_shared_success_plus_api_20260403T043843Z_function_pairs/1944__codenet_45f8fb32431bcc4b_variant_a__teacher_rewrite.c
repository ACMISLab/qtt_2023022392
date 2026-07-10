/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1944
 * Dataset record id: teacher::codenet_45f8fb32431bcc4b_variant_a::grounded_direct_v1
 * sample_id: codenet_45f8fb32431bcc4b_variant_a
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
int relink_and_weighted_sum(int *links,
                            int link_count,
                            int src,
                            int dest,
                            const int *weights,
                            int weight_count,
                            int stride,
                            long long *sum_out) {
    if (links == 0 || weights == 0 || sum_out == 0) {
        return -1;
    }

    if (link_count <= 0 || weight_count <= 0 || stride <= 0) {
        *sum_out = 0;
        return 0;
    }

    int replaced = 0;
    long long total = 0;

    for (int i = 0; i < link_count; i += stride) {
        int *slot = links + i;
        if (*slot == src) {
            *slot = dest;
            replaced++;
        }
    }

    for (int i = 0; i < link_count; ++i) {
        int idx = *(links + i);
        if (idx >= 0 && idx < weight_count) {
            int w = *(weights + idx);
            if ((i & 1) == 0) {
                total += w;
            } else if (w > 0) {
                total += w / 2;
            } else {
                total -= w;
            }
        } else {
            total -= 3;
        }
    }

    *sum_out = total;
    return replaced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relink_and_weighted_sum(int *links, int link_count, int src, int dest, const int *weights, int weight_count, int stride, long long *sum_out)
{
    if (links == 0 || weights == 0 || sum_out == 0) {
        return -1;
    }

    if (link_count <= 0 || weight_count <= 0 || stride <= 0) {
        *sum_out = 0;
        return 0;
    }

    const int steps = (link_count + stride - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax_rep = __riscv_vsetvl_e32m1((size_t)steps);
    vint32m1_t vrep = __riscv_vmv_v_x_i32m1(0, vlmax_rep);

    for (int k = 0; k < steps; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - k));
        int *base = links + (ptrdiff_t)k * (ptrdiff_t)stride;

        const vint32m1_t v_old = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
        const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v_old, src, vl);
        vrep = __riscv_vadd_vx_i32m1_m(m_eq, vrep, 1, vl);

        const vint32m1_t v_new = __riscv_vmerge_vxm_i32m1(v_old, dest, m_eq, vl);
        __riscv_vsse32_v_i32m1((int32_t *)base, byte_stride, v_new, vl);

        k += (int)vl;
    }

    const vint32m1_t vzero_rep = __riscv_vmv_v_x_i32m1(0, vlmax_rep);
    const vint32m1_t vrep_red = __riscv_vredsum_vs_i32m1_i32m1(vrep, vzero_rep, vlmax_rep);
    const int replaced = __riscv_vmv_x_s_i32m1_i32(vrep_red);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)link_count);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int i = 0; i < link_count; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(link_count - i));

        const vint32m1_t v_idx = __riscv_vle32_v_i32m1((const int32_t *)(links + i), vl);

        const vbool32_t m_ge0 = __riscv_vmsge_vx_i32m1_b32(v_idx, 0, vl);
        const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v_idx, weight_count, vl);
        const vbool32_t m_in = __riscv_vmand_mm_b32(m_ge0, m_lt, vl);

        vint32m1_t v_idx_clamped = __riscv_vmax_vx_i32m1(v_idx, 0, vl);
        v_idx_clamped = __riscv_vmin_vx_i32m1(v_idx_clamped, weight_count - 1, vl);

        const vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(v_idx_clamped);
        const vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx_u, 2, vl);
        const vint32m1_t vw = __riscv_vluxei32_v_i32m1((const int32_t *)weights, voff, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vpos = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        const vuint32m1_t odd01 = __riscv_vand_vx_u32m1(vpos, 1u, vl);
        const vbool32_t m_odd = __riscv_vmseq_vx_u32m1_b32(odd01, 1u, vl);

        const vbool32_t m_w_pos = __riscv_vmsgt_vx_i32m1_b32(vw, 0, vl);
        const vbool32_t m_odd_pos = __riscv_vmand_mm_b32(m_odd, m_w_pos, vl);
        const vbool32_t m_odd_nonpos = __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_w_pos, vl), vl);

        const vint32m1_t half = __riscv_vdiv_vx_i32m1(vw, 2, vl);
        const vint32m1_t negw = __riscv_vneg_v_i32m1(vw, vl);

        vint32m1_t contrib_in = vw;
        contrib_in = __riscv_vmerge_vvm_i32m1(contrib_in, half, m_odd_pos, vl);
        contrib_in = __riscv_vmerge_vvm_i32m1(contrib_in, negw, m_odd_nonpos, vl);

        const vint32m1_t vminus3 = __riscv_vmv_v_x_i32m1(-3, vl);
        const vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(vminus3, contrib_in, m_in, vl);

        const vint64m2_t contrib64 = __riscv_vsext_vf2_i64m2(contrib, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, contrib64, vl);

        i += (int)vl;
    }

    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vacc_red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
    const long long total = __riscv_vmv_x_s_i64m1_i64(vacc_red);

    *sum_out = total;
    return replaced;
}
