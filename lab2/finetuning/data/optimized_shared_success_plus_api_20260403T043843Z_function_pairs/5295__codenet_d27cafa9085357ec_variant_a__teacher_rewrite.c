/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5295
 * Dataset record id: teacher::codenet_d27cafa9085357ec_variant_a::grounded_direct_v1
 * sample_id: codenet_d27cafa9085357ec_variant_a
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
int build_union_stride_score(const int *edges, int edge_count, int node_count, int *parent, int *rank, int *component_size) {
    int score = 0;

    for (int i = 0; i < node_count; ++i) {
        parent[i] = i;
        rank[i] = 0;
        if (component_size[i] <= 0) {
            component_size[i] = 1;
        }
    }

    const int *e = edges;
    for (int i = 0; i < edge_count; ++i, e += 2) {
        int u = e[0];
        int v = e[1];

        if ((unsigned)u >= (unsigned)node_count || (unsigned)v >= (unsigned)node_count) {
            score -= 1;
            continue;
        }

        int ru = u;
        while (parent[ru] != ru) {
            parent[ru] = parent[parent[ru]];
            ru = parent[ru];
        }

        int rv = v;
        while (parent[rv] != rv) {
            parent[rv] = parent[parent[rv]];
            rv = parent[rv];
        }

        if (ru != rv) {
            if (rank[ru] < rank[rv]) {
                int t = ru;
                ru = rv;
                rv = t;
            }
            parent[rv] = ru;
            component_size[ru] += component_size[rv];
            if (rank[ru] == rank[rv]) {
                rank[ru] += 1;
            }
            score += component_size[ru];
        } else {
            score -= component_size[ru];
        }

        if ((i & 3) == 3 && score > 0) {
            score -= score / 8;
        }
    }

    int stride_sum = 0;
    for (int i = 1; i < node_count; i += 2) {
        int r = i;
        while (parent[r] != r) {
            r = parent[r];
        }
        if (component_size[r] > 1) {
            stride_sum += component_size[r];
        }
    }

    return score + stride_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_union_stride_score(const int *edges, int edge_count, int node_count, int *parent, int *rank, int *component_size)
{
    int score = 0;

    for (int i = 0; i < node_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(node_count - i));
        vuint32m1_t v_id = __riscv_vid_v_u32m1(vl);
        v_id = __riscv_vadd_vx_u32m1(v_id, (uint32_t)i, vl);
        vint32m1_t v_idx = __riscv_vreinterpret_v_u32m1_i32m1(v_id);
        __riscv_vse32_v_i32m1(parent + i, v_idx, vl);

        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(rank + i, v_zero, vl);

        vint32m1_t v_cs = __riscv_vle32_v_i32m1(component_size + i, vl);
        v_cs = __riscv_vmax_vx_i32m1(v_cs, 1, vl);
        __riscv_vse32_v_i32m1(component_size + i, v_cs, vl);

        i += (int)vl;
    }

    const int *e = edges;
    for (int i = 0; i < edge_count; ++i, e += 2) {
        int u = e[0];
        int v = e[1];

        if ((unsigned)u >= (unsigned)node_count || (unsigned)v >= (unsigned)node_count) {
            score -= 1;
            continue;
        }

        int ru = u;
        while (parent[ru] != ru) {
            parent[ru] = parent[parent[ru]];
            ru = parent[ru];
        }

        int rv = v;
        while (parent[rv] != rv) {
            parent[rv] = parent[parent[rv]];
            rv = parent[rv];
        }

        if (ru != rv) {
            if (rank[ru] < rank[rv]) {
                int t = ru;
                ru = rv;
                rv = t;
            }
            parent[rv] = ru;
            component_size[ru] += component_size[rv];
            if (rank[ru] == rank[rv]) {
                rank[ru] += 1;
            }
            score += component_size[ru];
        } else {
            score -= component_size[ru];
        }

        if ((i & 3) == 3 && score > 0) {
            score -= score / 8;
        }
    }

    int stride_sum = 0;
    for (int i = 1; i < node_count; i += 2) {
        int r = i;
        while (parent[r] != r) {
            r = parent[r];
        }
        if (component_size[r] > 1) {
            stride_sum += component_size[r];
        }
    }

    return score + stride_sum;
}
