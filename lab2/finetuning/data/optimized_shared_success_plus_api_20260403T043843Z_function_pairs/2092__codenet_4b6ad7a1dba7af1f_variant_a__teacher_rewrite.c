/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2092
 * Dataset record id: teacher::codenet_4b6ad7a1dba7af1f_variant_a::grounded_direct_v1
 * sample_id: codenet_4b6ad7a1dba7af1f_variant_a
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
int prim_mst_strided(const int *graph, int n, int stride, int start, int *parent, int *edge_cost, unsigned char *visited)
{
    int i, j, step;
    int total_weight = 0;
    const int INF = 0x3f3f3f3f;

    if (!graph || !parent || !edge_cost || !visited || n <= 0 || stride < n) {
        return -1;
    }

    if (start < 0 || start >= n) {
        start = 0;
    }

    for (i = 0; i < n; ++i) {
        parent[i] = -1;
        edge_cost[i] = INF;
        visited[i] = 0;
    }
    edge_cost[start] = 0;

    for (step = 0; step < n; ++step) {
        int u = -1;
        int best = INF;

        for (i = 0; i < n; ++i) {
            if (!visited[i] && edge_cost[i] < best) {
                best = edge_cost[i];
                u = i;
            }
        }

        if (u < 0 || best == INF) {
            return -1;
        }

        visited[u] = 1;
        if (parent[u] >= 0) {
            total_weight += edge_cost[u];
        }

        {
            const int *row = graph + u * stride;
            for (j = 0; j < n; ++j) {
                int w = row[j];
                if (j != u && w > 0 && !visited[j] && w < edge_cost[j]) {
                    edge_cost[j] = w;
                    parent[j] = u;
                }
            }
        }
    }

    return total_weight;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prim_mst_strided(const int *graph, int n, int stride, int start, int *parent, int *edge_cost, unsigned char *visited)
{
    int i, j, step;
    int total_weight = 0;
    const int INF = 0x3f3f3f3f;

    if (!graph || !parent || !edge_cost || !visited || n <= 0 || stride < n) {
        return -1;
    }

    if (start < 0 || start >= n) {
        start = 0;
    }

    for (i = 0; i < n; ++i) {
        parent[i] = -1;
        edge_cost[i] = INF;
        visited[i] = 0;
    }
    edge_cost[start] = 0;

    for (step = 0; step < n; ++step) {
        int u = -1;
        int best = INF;

        for (i = 0; i < n; ++i) {
            if (!visited[i] && edge_cost[i] < best) {
                best = edge_cost[i];
                u = i;
            }
        }

        if (u < 0 || best == INF) {
            return -1;
        }

        visited[u] = 1;
        if (parent[u] >= 0) {
            total_weight += edge_cost[u];
        }

        {
            const int *row = graph + u * stride;
            j = 0;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));

                vint32m4_t vrow = __riscv_vle32_v_i32m4((const int32_t *)(row + j), vl);
                vint32m4_t vcost = __riscv_vle32_v_i32m4((const int32_t *)(edge_cost + j), vl);
                vuint8m1_t vvis = __riscv_vle8_v_u8m1((const uint8_t *)(visited + j), vl);

                vbool8_t m_unvis = __riscv_vmseq_vx_u8m1_b8(vvis, 0, vl);
                vbool8_t m_pos = __riscv_vmsgt_vx_i32m4_b8(vrow, 0, vl);
                vbool8_t m_better = __riscv_vmslt_vv_i32m4_b8(vrow, vcost, vl);

                vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
                vuint32m4_t vidx = __riscv_vadd_vx_u32m4(vid, (uint32_t)j, vl);
                vbool8_t m_notu = __riscv_vmsne_vx_u32m4_b8(vidx, (uint32_t)u, vl);

                vbool8_t m = __riscv_vmand_mm_b8(m_unvis, m_pos, vl);
                m = __riscv_vmand_mm_b8(m, m_better, vl);
                m = __riscv_vmand_mm_b8(m, m_notu, vl);

                __riscv_vse32_v_i32m4_m(m, (int32_t *)(edge_cost + j), vrow, vl);
                vint32m4_t vu = __riscv_vmv_v_x_i32m4(u, vl);
                __riscv_vse32_v_i32m4_m(m, (int32_t *)(parent + j), vu, vl);

                j += (int)vl;
            }
        }
    }

    return total_weight;
}
