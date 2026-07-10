/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2968
 * Dataset record id: teacher::codenet_6d9379e8f924f4cb_variant_a::grounded_direct_v1
 * sample_id: codenet_6d9379e8f924f4cb_variant_a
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
void select_heavy_child_metrics(
    int n,
    const int *adj_offset,
    const int *adj_nodes,
    const int *parent,
    const int *subtree_size,
    const int *edge_penalty,
    int penalty_stride,
    int *heavy_child,
    int *light_subtree_sum,
    int *heavy_score
) {
    for (int u = 0; u < n; ++u) {
        int begin = adj_offset[u];
        int end = adj_offset[u + 1];
        int best_child = -1;
        int best_value = -2147483647 - 1;
        int subtotal = 0;

        for (int e = begin; e < end; ++e) {
            int v = adj_nodes[e];
            if (v == parent[u]) {
                continue;
            }

            int sz = subtree_size[v];
            int penalty = edge_penalty[e * penalty_stride];
            int value = sz - penalty;
            subtotal += sz;

            if (value > best_value ||
                (value == best_value &&
                 (best_child < 0 ||
                  sz > subtree_size[best_child] ||
                  (sz == subtree_size[best_child] && v < best_child)))) {
                best_value = value;
                best_child = v;
            }
        }

        heavy_child[u] = best_child;
        if (best_child >= 0) {
            heavy_score[u] = best_value;
            light_subtree_sum[u] = subtotal - subtree_size[best_child];
        } else {
            heavy_score[u] = 0;
            light_subtree_sum[u] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void select_heavy_child_metrics(int n, const int *adj_offset, const int *adj_nodes, const int *parent, const int *subtree_size, const int *edge_penalty, int penalty_stride, int *heavy_child, int *light_subtree_sum, int *heavy_score)
{
    ptrdiff_t penalty_byte_stride = (ptrdiff_t)penalty_stride * (ptrdiff_t)sizeof(int);
    const int int_min = (-2147483647 - 1);
    const int int_max = 2147483647;
    for (int u = 0; u < n; ++u) {
        int begin = adj_offset[u];
        int end = adj_offset[u + 1];
        int best_child = -1;
        int best_value = int_min;
        int best_sz = int_min;
        int subtotal = 0;
        int pu = parent[u];
        int e = begin;

        int edges = end - begin;
        if (edges > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)edges);

            vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v_best_val = __riscv_vmv_v_x_i32m1(int_min, vl);
            vint32m1_t v_best_sz = __riscv_vmv_v_x_i32m1(int_min, vl);
            vint32m1_t v_best_node = __riscv_vmv_v_x_i32m1(int_max, vl);

            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t m_any = __riscv_vmsne_vx_i32m1_b32(v_zero, 0, vl);

            for (; e + (int)vl <= end; e += (int)vl) {
                vint32m1_t v_nodes = __riscv_vle32_v_i32m1((const int32_t *)(adj_nodes + e), vl);
                const int32_t *pen_base = (const int32_t *)(edge_penalty + (ptrdiff_t)e * (ptrdiff_t)penalty_stride);
                vint32m1_t v_penalty = __riscv_vlse32_v_i32m1(pen_base, penalty_byte_stride, vl);

                vbool32_t m_not_parent = __riscv_vmsne_vx_i32m1_b32(v_nodes, pu, vl);
                m_any = __riscv_vmor_mm_b32(m_any, m_not_parent, vl);

                vuint32m1_t v_off = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(v_nodes), 2, vl);
                vint32m1_t v_sz = __riscv_vluxei32_v_i32m1((const int32_t *)subtree_size, v_off, vl);
                vint32m1_t v_val = __riscv_vsub_vv_i32m1(v_sz, v_penalty, vl);

                vint32m1_t v_sz_add = __riscv_vmerge_vvm_i32m1(v_zero, v_sz, m_not_parent, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_sz_add, vl);

                vbool32_t m_val_gt = __riscv_vmsgt_vv_i32m1_b32(v_val, v_best_val, vl);
                vbool32_t m_val_eq = __riscv_vmseq_vv_i32m1_b32(v_val, v_best_val, vl);
                vbool32_t m_sz_gt = __riscv_vmsgt_vv_i32m1_b32(v_sz, v_best_sz, vl);
                vbool32_t m_sz_eq = __riscv_vmseq_vv_i32m1_b32(v_sz, v_best_sz, vl);
                vbool32_t m_node_lt = __riscv_vmslt_vv_i32m1_b32(v_nodes, v_best_node, vl);

                vbool32_t m_tie = __riscv_vmand_mm_b32(m_sz_eq, m_node_lt, vl);
                m_tie = __riscv_vmor_mm_b32(m_sz_gt, m_tie, vl);
                m_tie = __riscv_vmand_mm_b32(m_val_eq, m_tie, vl);

                vbool32_t m_update = __riscv_vmor_mm_b32(m_val_gt, m_tie, vl);
                m_update = __riscv_vmand_mm_b32(m_update, m_not_parent, vl);

                v_best_val = __riscv_vmerge_vvm_i32m1(v_best_val, v_val, m_update, vl);
                v_best_sz = __riscv_vmerge_vvm_i32m1(v_best_sz, v_sz, m_update, vl);
                v_best_node = __riscv_vmerge_vvm_i32m1(v_best_node, v_nodes, m_update, vl);
            }

            vint32m1_t v_subtot = __riscv_vredsum_vs_i32m1_i32m1(v_sum, v_zero, vl);
            subtotal = __riscv_vmv_x_s_i32m1_i32(v_subtot);

            if (__riscv_vcpop_m_b32(m_any, vl) != 0) {
                int32_t val_buf[vl];
                int32_t sz_buf[vl];
                int32_t node_buf[vl];

                __riscv_vse32_v_i32m1(val_buf, v_best_val, vl);
                __riscv_vse32_v_i32m1(sz_buf, v_best_sz, vl);
                __riscv_vse32_v_i32m1(node_buf, v_best_node, vl);

                for (size_t lane = 0; lane < vl; ++lane) {
                    int v = (int)node_buf[lane];
                    if (v == int_max) {
                        continue;
                    }
                    int value = (int)val_buf[lane];
                    int sz = (int)sz_buf[lane];
                    if (best_child < 0 ||
                        value > best_value ||
                        (value == best_value &&
                         (sz > best_sz || (sz == best_sz && v < best_child)))) {
                        best_value = value;
                        best_child = v;
                        best_sz = sz;
                    }
                }
            }

            for (; e < end; ++e) {
                int v = adj_nodes[e];
                if (v == pu) {
                    continue;
                }
                int sz = subtree_size[v];
                int penalty = edge_penalty[e * penalty_stride];
                int value = sz - penalty;
                subtotal += sz;
                if (best_child < 0 ||
                    value > best_value ||
                    (value == best_value &&
                     (sz > best_sz || (sz == best_sz && v < best_child)))) {
                    best_value = value;
                    best_child = v;
                    best_sz = sz;
                }
            }
        }

        heavy_child[u] = best_child;
        if (best_child >= 0) {
            heavy_score[u] = best_value;
            light_subtree_sum[u] = subtotal - best_sz;
        } else {
            heavy_score[u] = 0;
            light_subtree_sum[u] = 0;
        }
    }
}
