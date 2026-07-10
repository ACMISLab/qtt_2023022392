/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6439
 * Dataset record id: teacher::codenet_867af370ae426098_variant_a::spill_safe_v1
 * sample_id: codenet_867af370ae426098_variant_a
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
long long select_stride_forest_score(
    const int *src,
    const int *dst,
    const int *weight,
    int edge_count,
    int vertex_count,
    int stride,
    int *parent,
    int *rank,
    long long *node_load,
    int *picked_edge_pos,
    int picked_cap)
{
    if (!src || !dst || !weight || !parent || !rank || !node_load || !picked_edge_pos) return 0;
    if (edge_count <= 0 || vertex_count <= 0 || stride <= 0 || picked_cap <= 0) return 0;

    int v = 0;
    while (v < vertex_count) {
        parent[v] = v;
        rank[v] = 0;
        node_load[v] = 0;
        ++v;
    }

    int i = 0;
    int chosen = 0;
    long long accepted_sum = 0;
    long long rejected_sum = 0;

    while (i < edge_count && chosen < picked_cap && chosen < vertex_count - 1) {
        int pos = i * stride;
        ++i;

        int u = src[pos];
        int vtx = dst[pos];
        int c = weight[pos];

        if ((unsigned)u >= (unsigned)vertex_count || (unsigned)vtx >= (unsigned)vertex_count) {
            long long pen = (long long)c;
            if (pen < 0) pen = -pen;
            rejected_sum += pen;
            continue;
        }

        int ru = u;
        while (parent[ru] != ru) {
            parent[ru] = parent[parent[ru]];
            ru = parent[ru];
        }

        int rv = vtx;
        while (parent[rv] != rv) {
            parent[rv] = parent[parent[rv]];
            rv = parent[rv];
        }

        if (ru != rv) {
            if (rank[ru] < rank[rv]) {
                parent[ru] = rv;
            } else if (rank[ru] > rank[rv]) {
                parent[rv] = ru;
            } else {
                parent[rv] = ru;
                rank[ru] += 1;
            }

            picked_edge_pos[chosen] = pos;
            ++chosen;
            accepted_sum += (long long)c;
            node_load[u] += (long long)c;
            node_load[vtx] += (long long)c;
        } else {
            long long pen = (long long)c;
            if (pen < 0) pen = -pen;
            rejected_sum += pen;
        }
    }

    int k = 0;
    long long load_bonus = 0;
    while (k < vertex_count) {
        if (node_load[k] > 0) {
            load_bonus += node_load[k];
        } else if ((k & 1) == 0) {
            load_bonus += node_load[k] / 2;
        }
        ++k;
    }

    return accepted_sum - rejected_sum + load_bonus;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long select_stride_forest_score(const int *src, const int *dst, const int *weight, int edge_count, int vertex_count, int stride, int *parent, int *rank, long long *node_load, int *picked_edge_pos, int picked_cap)
{
    if (!src || !dst || !weight || !parent || !rank || !node_load || !picked_edge_pos) return 0;
    if (edge_count <= 0 || vertex_count <= 0 || stride <= 0 || picked_cap <= 0) return 0;

    for (int v = 0; v < vertex_count; ++v) {
        parent[v] = v;
        rank[v] = 0;
        node_load[v] = 0;
    }

    int chosen = 0;
    long long accepted_sum = 0;
    long long rejected_sum = 0;

    const int *src_ptr = src;
    const int *dst_ptr = dst;
    const int *w_ptr = weight;
    for (int e = 0, pos = 0; e < edge_count && chosen < picked_cap && chosen < vertex_count - 1; ++e, pos += stride) {
        int u = *src_ptr;
        int vtx = *dst_ptr;
        int c = *w_ptr;
        src_ptr += stride;
        dst_ptr += stride;
        w_ptr += stride;

        if ((unsigned)u >= (unsigned)vertex_count || (unsigned)vtx >= (unsigned)vertex_count) {
            long long pen = (long long)c;
            if (pen < 0) pen = -pen;
            rejected_sum += pen;
            continue;
        }

        int ru = u;
        while (parent[ru] != ru) {
            parent[ru] = parent[parent[ru]];
            ru = parent[ru];
        }

        int rv = vtx;
        while (parent[rv] != rv) {
            parent[rv] = parent[parent[rv]];
            rv = parent[rv];
        }

        if (ru != rv) {
            if (rank[ru] < rank[rv]) {
                parent[ru] = rv;
            } else if (rank[ru] > rank[rv]) {
                parent[rv] = ru;
            } else {
                parent[rv] = ru;
                rank[ru] += 1;
            }

            picked_edge_pos[chosen] = pos;
            ++chosen;
            accepted_sum += (long long)c;
            node_load[u] += (long long)c;
            node_load[vtx] += (long long)c;
        } else {
            long long pen = (long long)c;
            if (pen < 0) pen = -pen;
            rejected_sum += pen;
        }
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)vertex_count);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vacc = vzero;
    for (int k = 0; k < vertex_count; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(vertex_count - k));

        vint64m1_t vx = __riscv_vle64_v_i64m1((const int64_t *)(node_load + k), vl);
        vbool64_t m_pos = __riscv_vmslt_vv_i64m1_b64(vzero, vx, vl);
        vbool64_t m_nonpos = __riscv_vmnot_m_b64(m_pos, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vidx = __riscv_vadd_vx_u64m1(vid, (uint64_t)k, vl);
        vuint64m1_t vpar = __riscv_vand_vx_u64m1(vidx, 1u, vl);
        vbool64_t m_even = __riscv_vmseq_vx_u64m1_b64(vpar, 0u, vl);
        vbool64_t m_nonpos_even = __riscv_vmand_mm_b64(m_nonpos, m_even, vl);

        vbool64_t m_neg = __riscv_vmslt_vx_i64m1_b64(vx, 0, vl);
        vint64m1_t vlsb = __riscv_vand_vx_i64m1(vx, 1, vl);
        vbool64_t m_odd = __riscv_vmsne_vx_i64m1_b64(vlsb, 0, vl);
        vbool64_t m_neg_odd = __riscv_vmand_mm_b64(m_neg, m_odd, vl);
        vint64m1_t vcorr = __riscv_vmerge_vxm_i64m1(vzero, 1, m_neg_odd, vl);
        vint64m1_t vx_corr = __riscv_vadd_vv_i64m1(vx, vcorr, vl);
        vint64m1_t vx_div2 = __riscv_vsra_vx_i64m1(vx_corr, 1, vl);

        vint64m1_t vcontrib = vzero;
        vcontrib = __riscv_vmerge_vvm_i64m1(vcontrib, vx_div2, m_nonpos_even, vl);
        vcontrib = __riscv_vmerge_vvm_i64m1(vcontrib, vx, m_pos, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, vcontrib, vl);

        k += (int)vl;
    }
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero, vlmax);
    long long load_bonus = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    return accepted_sum - rejected_sum + load_bonus;
}
