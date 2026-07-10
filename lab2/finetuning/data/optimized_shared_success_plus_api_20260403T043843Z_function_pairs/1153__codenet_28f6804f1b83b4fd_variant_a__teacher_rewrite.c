/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1153
 * Dataset record id: teacher::codenet_28f6804f1b83b4fd_variant_a::grounded_direct_v1
 * sample_id: codenet_28f6804f1b83b4fd_variant_a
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
int build_forest_cost_from_strided_edges(int V, int E, const int *edges, int stride, int *parent, int *rank)
{
    if (V <= 0 || E < 0 || stride < 3 || parent == 0 || rank == 0 || (E > 0 && edges == 0)) {
        return -1;
    }

    for (int i = 0; i < V; ++i) {
        parent[i] = i;
        rank[i] = 0;
    }

    int picked = 0;
    int total_cost = 0;

    for (int e = 0; e < E && picked < V - 1; ++e) {
        const int *edge = edges + e * stride;
        int u = edge[0];
        int v = edge[1];
        int w = edge[2];

        if ((unsigned)u >= (unsigned)V || (unsigned)v >= (unsigned)V) {
            continue;
        }

        int ru = u;
        while (parent[ru] != ru) {
            ru = parent[ru];
        }

        int rv = v;
        while (parent[rv] != rv) {
            rv = parent[rv];
        }

        if (ru == rv) {
            continue;
        }

        int x = u;
        while (parent[x] != x) {
            int p = parent[x];
            parent[x] = ru;
            x = p;
        }

        x = v;
        while (parent[x] != x) {
            int p = parent[x];
            parent[x] = rv;
            x = p;
        }

        if (rank[ru] < rank[rv]) {
            parent[ru] = rv;
        } else if (rank[ru] > rank[rv]) {
            parent[rv] = ru;
        } else {
            parent[rv] = ru;
            rank[ru] += 1;
        }

        total_cost += w;
        picked += 1;
    }

    return (picked == V - 1) ? total_cost : -2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_forest_cost_from_strided_edges(int V, int E, const int *edges, int stride, int *parent, int *rank)
{
    if (V <= 0 || E < 0 || stride < 3 || parent == 0 || rank == 0 || (E > 0 && edges == 0)) {
        return -1;
    }

    for (int i = 0; i < V; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(V - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vparent = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(parent + i), vparent, vl);
        __riscv_vse32_v_i32m1((int32_t *)(rank + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    int picked = 0;
    int total_cost = 0;

    for (int e = 0; e < E && picked < V - 1; ++e) {
        const int *edge = edges + e * stride;
        int u = edge[0];
        int v = edge[1];
        int w = edge[2];

        if ((unsigned)u >= (unsigned)V || (unsigned)v >= (unsigned)V) {
            continue;
        }

        int ru = u;
        while (parent[ru] != ru) {
            ru = parent[ru];
        }

        int rv = v;
        while (parent[rv] != rv) {
            rv = parent[rv];
        }

        if (ru == rv) {
            continue;
        }

        int x = u;
        while (parent[x] != x) {
            int p = parent[x];
            parent[x] = ru;
            x = p;
        }

        x = v;
        while (parent[x] != x) {
            int p = parent[x];
            parent[x] = rv;
            x = p;
        }

        if (rank[ru] < rank[rv]) {
            parent[ru] = rv;
        } else if (rank[ru] > rank[rv]) {
            parent[rv] = ru;
        } else {
            parent[rv] = ru;
            rank[ru] += 1;
        }

        total_cost += w;
        picked += 1;
    }

    return (picked == V - 1) ? total_cost : -2;
}
