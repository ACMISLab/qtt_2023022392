/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3391
 * Dataset record id: teacher::codenet_80f92aef93cfefd3_variant_a::grounded_direct_v1
 * sample_id: codenet_80f92aef93cfefd3_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int augment_first_admissible_path(
    int node_count,
    int source,
    int sink,
    const int *row_offsets,
    const int *col_indices,
    int *residual_cap,
    const int *reverse_edge,
    unsigned char *visited,
    int *edge_path,
    int max_path_len,
    int push_limit
) {
    if (node_count <= 0 || source < 0 || sink < 0 ||
        source >= node_count || sink >= node_count ||
        push_limit <= 0 || max_path_len <= 0) {
        return 0;
    }

    if (source == sink) {
        return push_limit;
    }

    for (int i = 0; i < node_count; ++i) {
        visited[i] = 0;
    }

    int cur = source;
    int depth = 0;
    int pushed = push_limit;

    while (cur != sink) {
        visited[cur] = 1;
        int chosen_edge = -1;

        for (int e = row_offsets[cur]; e < row_offsets[cur + 1]; ++e) {
            int to = col_indices[e];
            int cap = residual_cap[e];
            if (!visited[to] && cap > 0) {
                chosen_edge = e;
                if (cap < pushed) {
                    pushed = cap;
                }
                break;
            }
        }

        if (chosen_edge < 0 || depth >= max_path_len) {
            return 0;
        }

        edge_path[depth++] = chosen_edge;
        cur = col_indices[chosen_edge];
    }

    for (int i = 0; i < depth; ++i) {
        int e = edge_path[i];
        int r = reverse_edge[e];
        residual_cap[e] -= pushed;
        residual_cap[r] += pushed;
    }

    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int augment_first_admissible_path(int node_count, int source, int sink, const int *row_offsets, const int *col_indices, int *residual_cap, const int *reverse_edge, unsigned char *visited, int *edge_path, int max_path_len, int push_limit)
{
    if (node_count <= 0 || source < 0 || sink < 0 ||
        source >= node_count || sink >= node_count ||
        push_limit <= 0 || max_path_len <= 0) {
        return 0;
    }

    if (source == sink) {
        return push_limit;
    }

    int i = 0;
    while (i < node_count) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(node_count - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(visited + i, vz, vl);
        i += (int)vl;
    }

    int cur = source;
    int depth = 0;
    int pushed = push_limit;

    while (cur != sink) {
        visited[cur] = 1;
        int chosen_edge = -1;

        for (int e = row_offsets[cur]; e < row_offsets[cur + 1]; ++e) {
            int to = col_indices[e];
            int cap = residual_cap[e];
            if (!visited[to] && cap > 0) {
                chosen_edge = e;
                if (cap < pushed) {
                    pushed = cap;
                }
                break;
            }
        }

        if (chosen_edge < 0 || depth >= max_path_len) {
            return 0;
        }

        edge_path[depth++] = chosen_edge;
        cur = col_indices[chosen_edge];
    }

    for (int k = 0; k < depth; ++k) {
        int e = edge_path[k];
        int r = reverse_edge[e];
        residual_cap[e] -= pushed;
        residual_cap[r] += pushed;
    }

    return pushed;
}
