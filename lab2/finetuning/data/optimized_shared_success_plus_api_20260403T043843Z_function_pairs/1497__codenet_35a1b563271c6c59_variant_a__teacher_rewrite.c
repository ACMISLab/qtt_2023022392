/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1497
 * Dataset record id: teacher::codenet_35a1b563271c6c59_variant_a::grounded_direct_v1
 * sample_id: codenet_35a1b563271c6c59_variant_a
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
long long compute_ancestor_profile(const int *parent, int n, int levels, int *up, const int *hop_counts, int hop_len, int threshold, int *out_nodes) {
    if (parent == 0 || up == 0 || hop_counts == 0 || out_nodes == 0 || n <= 0 || levels <= 0 || hop_len <= 0) {
        return -1;
    }

    for (int v = 0; v < n; ++v) {
        int p = parent[v];
        int *row = up + v * levels;
        if (p < 0 || p >= n) {
            p = v;
        }
        row[0] = p;
    }

    for (int level = 1; level < levels; ++level) {
        int prev = level - 1;
        for (int v = 0; v < n; ++v) {
            int *row = up + v * levels;
            int mid = row[prev];
            if (mid < 0 || mid >= n) {
                row[level] = v;
            } else {
                int *mid_row = up + mid * levels;
                row[level] = mid_row[prev];
            }
        }
    }

    long long sum = 0;
    for (int v = 0; v < n; ++v) {
        int node = v;
        int remain = hop_counts[(v * 3) % hop_len];
        if (remain < 0) {
            remain = 0;
        }

        int bit = 0;
        while (remain > 0 && bit < levels) {
            if (remain & 1) {
                node = up[node * levels + bit];
            }
            remain >>= 1;
            ++bit;
        }

        if (node < threshold) {
            out_nodes[v] = threshold;
            sum += (long long)(threshold - node);
        } else {
            out_nodes[v] = node;
            sum += (long long)node;
        }
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compute_ancestor_profile(const int *parent, int n, int levels, int *up, const int *hop_counts, int hop_len, int threshold, int *out_nodes)
{
    if (parent == 0 || up == 0 || hop_counts == 0 || out_nodes == 0 || n <= 0 || levels <= 0 || hop_len <= 0) {
        return -1;
    }

    for (int v = 0; v < n; ++v) {
        int p = parent[v];
        int *row = up + v * levels;
        if (p < 0 || p >= n) {
            p = v;
        }
        row[0] = p;
    }

    for (int level = 1; level < levels; ++level) {
        int prev = level - 1;
        for (int v = 0; v < n; ++v) {
            int *row = up + v * levels;
            int mid = row[prev];
            if (mid < 0 || mid >= n) {
                row[level] = v;
            } else {
                int *mid_row = up + mid * levels;
                row[level] = mid_row[prev];
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e32mf2((size_t)n);
    vint64m1_t vsum_acc = __riscv_vmv_v_x_i64m1(0, vlmax);

    for (int v = 0; v < n; ) {
        size_t vl = __riscv_vsetvl_e32mf2((size_t)(n - v));

        vuint32mf2_t vid = __riscv_vid_v_u32mf2(vl);
        vuint32mf2_t vpos_u = __riscv_vadd_vx_u32mf2(vid, (uint32_t)v, vl);
        vint32mf2_t vnode = __riscv_vreinterpret_v_u32mf2_i32mf2(vpos_u);

        vuint32mf2_t vtmp = __riscv_vmul_vx_u32mf2(vpos_u, (uint32_t)3, vl);
        vuint32mf2_t vhop_idx = __riscv_vremu_vx_u32mf2(vtmp, (uint32_t)hop_len, vl);
        vuint32mf2_t vhop_off = __riscv_vsll_vx_u32mf2(vhop_idx, 2, vl);
        vint32mf2_t vrem = __riscv_vluxei32_v_i32mf2((const int32_t *)hop_counts, vhop_off, vl);

        vbool64_t m_neg = __riscv_vmslt_vx_i32mf2_b64(vrem, 0, vl);
        vint32mf2_t vzero32 = __riscv_vmv_v_x_i32mf2(0, vl);
        vrem = __riscv_vmerge_vvm_i32mf2(vrem, vzero32, m_neg, vl);
        vuint32mf2_t vrem_u = __riscv_vreinterpret_v_i32mf2_u32mf2(vrem);

        for (int bit = 0; bit < levels; ++bit) {
            vuint32mf2_t vlsb = __riscv_vand_vx_u32mf2(vrem_u, (uint32_t)1, vl);
            vbool64_t m_step = __riscv_vmsne_vx_u32mf2_b64(vlsb, 0, vl);

            vuint32mf2_t vnode_u = __riscv_vreinterpret_v_i32mf2_u32mf2(vnode);
            vuint32mf2_t vbase = __riscv_vmul_vx_u32mf2(vnode_u, (uint32_t)levels, vl);
            vbase = __riscv_vadd_vx_u32mf2(vbase, (uint32_t)bit, vl);
            vuint32mf2_t voff = __riscv_vsll_vx_u32mf2(vbase, 2, vl);
            vint32mf2_t vnext = __riscv_vluxei32_v_i32mf2((const int32_t *)up, voff, vl);
            vnode = __riscv_vmerge_vvm_i32mf2(vnode, vnext, m_step, vl);

            vrem_u = __riscv_vsrl_vx_u32mf2(vrem_u, 1, vl);
        }

        vbool64_t m_lt = __riscv_vmslt_vx_i32mf2_b64(vnode, threshold, vl);
        vint32mf2_t vout = __riscv_vmerge_vxm_i32mf2(vnode, threshold, m_lt, vl);
        __riscv_vse32_v_i32mf2((int32_t *)(out_nodes + v), vout, vl);

        vint32mf2_t vth = __riscv_vmv_v_x_i32mf2(threshold, vl);
        vint32mf2_t vdiff = __riscv_vsub_vv_i32mf2(vth, vnode, vl);
        vint32mf2_t vcontrib = __riscv_vmerge_vvm_i32mf2(vnode, vdiff, m_lt, vl);
        vint64m1_t vcontrib64 = __riscv_vwadd_vx_i64m1(vcontrib, 0, vl);
        vsum_acc = __riscv_vadd_vv_i64m1(vsum_acc, vcontrib64, vl);

        v += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsum_acc, vzero64, vlmax);
    int64_t sum = 0;
    __riscv_vse64_v_i64m1(&sum, vred, (size_t)1);
    return (long long)sum;
}
