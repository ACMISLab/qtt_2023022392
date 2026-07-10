/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1447
 * Dataset record id: teacher::codenet_344430cbb235c222_variant_a::grounded_direct_v1
 * sample_id: codenet_344430cbb235c222_variant_a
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
int update_cost_frontier(const int *edge_cost,
                         int node_count,
                         int row_stride,
                         const int *frontier,
                         int frontier_count,
                         int no_edge,
                         int *dist,
                         unsigned char *closed,
                         int *next_open_node)
{
    int updates = 0;

    for (int f = 0; f < frontier_count; ++f) {
        int src = frontier[f];
        if (src < 0 || src >= node_count || closed[src]) {
            continue;
        }

        int base = dist[src];
        int row_base = src * row_stride;

        for (int dst = 0; dst < node_count; dst += 2) {
            int w0 = edge_cost[row_base + dst];
            if (!closed[dst] && w0 != no_edge) {
                int cand0 = base + w0;
                if (cand0 < dist[dst]) {
                    dist[dst] = cand0;
                    updates++;
                }
            }

            int d1 = dst + 1;
            if (d1 < node_count) {
                int w1 = edge_cost[row_base + d1];
                if (!closed[d1] && w1 != no_edge) {
                    int cand1 = base + w1;
                    if (cand1 < dist[d1]) {
                        dist[d1] = cand1;
                        updates++;
                    }
                }
            }
        }
    }

    int best_idx = -1;
    int best_val = 0;
    for (int i = 0; i < node_count; ++i) {
        if (!closed[i] && (best_idx < 0 || dist[i] < best_val)) {
            best_idx = i;
            best_val = dist[i];
        }
    }

    if (next_open_node) {
        *next_open_node = best_idx;
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_cost_frontier(const int *edge_cost, int node_count, int row_stride, const int *frontier, int frontier_count, int no_edge, int *dist, unsigned char *closed, int *next_open_node)
{
    size_t vl = __riscv_vsetvlmax_e32m4();
    vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
    vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
    vint32m4_t vupdates = vzero;

    for (int f = 0; f < frontier_count; ++f) {
        int src = frontier[f];
        if (src < 0 || src >= node_count || closed[src]) {
            continue;
        }

        int base = dist[src];
        int row_base = src * row_stride;
        const int *row = edge_cost + row_base;

        for (int dst = 0; dst < node_count; dst += (int)vl) {
            vuint32m4_t vind = __riscv_vadd_vx_u32m4(vid, (uint32_t)dst, vl);
            vbool8_t m_in = __riscv_vmsltu_vx_u32m4_b8(vind, (uint32_t)node_count, vl);

            vuint8m1_t vclosed = __riscv_vle8_v_u8m1_m(m_in, (const unsigned char *)(closed + dst), vl);
            vbool8_t m_open = __riscv_vmseq_vx_u8m1_b8(vclosed, (uint8_t)0, vl);

            vint32m4_t vw = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(row + dst), vl);
            vbool8_t m_edge = __riscv_vmsne_vx_i32m4_b8(vw, (int32_t)no_edge, vl);
            vbool8_t m_valid = __riscv_vmand_mm_b8(m_in, m_open, vl);
            m_valid = __riscv_vmand_mm_b8(m_valid, m_edge, vl);

            vint32m4_t vd = __riscv_vle32_v_i32m4_m(m_in, (const int32_t *)(dist + dst), vl);
            vint32m4_t vcand = __riscv_vadd_vx_i32m4(vw, (int32_t)base, vl);
            vbool8_t m_lt = __riscv_vmslt_vv_i32m4_b8(vcand, vd, vl);
            vbool8_t m_upd = __riscv_vmand_mm_b8(m_valid, m_lt, vl);

            __riscv_vse32_v_i32m4_m(m_upd, (int32_t *)(dist + dst), vcand, vl);

            vint32m4_t vinc = __riscv_vmerge_vxm_i32m4(vzero, 1, m_upd, vl);
            vupdates = __riscv_vadd_vv_i32m4(vupdates, vinc, vl);
        }
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m4_i32m1(vupdates, vzero1, vl);
    int updates = __riscv_vmv_x_s_i32m1_i32(vsum);

    int best_idx = -1;
    int best_val = 0;
    for (int i = 0; i < node_count; ++i) {
        if (!closed[i] && (best_idx < 0 || dist[i] < best_val)) {
            best_idx = i;
            best_val = dist[i];
        }
    }

    if (next_open_node) {
        *next_open_node = best_idx;
    }

    return updates;
}
