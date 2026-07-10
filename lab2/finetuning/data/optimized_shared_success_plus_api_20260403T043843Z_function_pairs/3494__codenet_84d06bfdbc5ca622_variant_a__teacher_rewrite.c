/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3494
 * Dataset record id: teacher::codenet_84d06bfdbc5ca622_variant_a::grounded_direct_v1
 * sample_id: codenet_84d06bfdbc5ca622_variant_a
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
void shortest_path_relax_strided(const int *edge_triplets, int edge_count, int edge_stride, int vertex_count, int source, int *dist)
{
    const int INF = 1073741823;
    if (vertex_count <= 0 || edge_count < 0 || edge_stride < 3 || edge_triplets == 0 || dist == 0) {
        return;
    }

    for (int i = 0; i < vertex_count; ++i) {
        dist[i] = INF;
    }

    if (source < 0 || source >= vertex_count) {
        return;
    }
    dist[source] = 0;

    for (int pass = 0; pass < vertex_count - 1; ++pass) {
        int updated = 0;

        for (int e = 0; e < edge_count; ++e) {
            const int *edge = edge_triplets + e * edge_stride;
            int u = edge[0];
            int v = edge[1];
            int w = edge[2];

            if (u < 0 || u >= vertex_count || v < 0 || v >= vertex_count) {
                continue;
            }

            int du = dist[u];
            if (du == INF) {
                continue;
            }

            long long cand_ll = (long long)du + (long long)w;
            int cand;
            if (cand_ll > (long long)INF) {
                cand = INF;
            } else if (cand_ll < -(long long)INF) {
                cand = -INF;
            } else {
                cand = (int)cand_ll;
            }

            if (cand < dist[v]) {
                dist[v] = cand;
                updated = 1;
            }
        }

        if (!updated) {
            break;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shortest_path_relax_strided(const int *edge_triplets, int edge_count, int edge_stride, int vertex_count, int source, int *dist)
{
    const int INF = 1073741823;
    if (vertex_count <= 0 || edge_count < 0 || edge_stride < 3 || edge_triplets == 0 || dist == 0) {
        return;
    }

    for (int i = 0; i < vertex_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(vertex_count - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
        __riscv_vse32_v_i32m1(dist + i, vinf, vl);
        i += (int)vl;
    }

    if (source < 0 || source >= vertex_count) {
        return;
    }
    dist[source] = 0;

    for (int pass = 0; pass < vertex_count - 1; ++pass) {
        int updated = 0;

        for (int e = 0; e < edge_count; ++e) {
            const int *edge = edge_triplets + (long long)e * (long long)edge_stride;
            int u = edge[0];
            int v = edge[1];
            int w = edge[2];

            if (u < 0 || u >= vertex_count || v < 0 || v >= vertex_count) {
                continue;
            }

            int du = dist[u];
            if (du == INF) {
                continue;
            }

            long long cand_ll = (long long)du + (long long)w;
            int cand;
            if (cand_ll > (long long)INF) {
                cand = INF;
            } else if (cand_ll < -(long long)INF) {
                cand = -INF;
            } else {
                cand = (int)cand_ll;
            }

            if (cand < dist[v]) {
                dist[v] = cand;
                updated = 1;
            }
        }

        if (!updated) {
            break;
        }
    }
}
