/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5395
 * Dataset record id: teacher::codenet_d68ef28aa2919b67_variant_a::grounded_direct_v1
 * sample_id: codenet_d68ef28aa2919b67_variant_a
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
long long build_forest_cost(int node_count, int edge_count, const int *from, const int *to, const int *weight, int *parent, int *size) {
    long long total_cost = 0;

    for (int i = 0; i < node_count; ++i) {
        parent[i] = i;
        size[i] = 1;
    }

    for (int e = 0; e < edge_count; ++e) {
        int a = from[e];
        int b = to[e];

        if ((unsigned)a >= (unsigned)node_count || (unsigned)b >= (unsigned)node_count) {
            continue;
        }

        int ra = a;
        while (parent[ra] != ra) {
            parent[ra] = parent[parent[ra]];
            ra = parent[ra];
        }

        int rb = b;
        while (parent[rb] != rb) {
            parent[rb] = parent[parent[rb]];
            rb = parent[rb];
        }

        if (ra != rb) {
            if (size[ra] < size[rb]) {
                int tmp = ra;
                ra = rb;
                rb = tmp;
            }
            parent[rb] = ra;
            size[ra] += size[rb];
            total_cost += (long long)weight[e];
        }
    }

    return total_cost;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_forest_cost(int node_count, int edge_count, const int *from, const int *to, const int *weight, int *parent, int *size)
{
    for (int i = 0; i < node_count;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(node_count - i));
        vuint32m4_t vid = __riscv_vid_v_u32m4(vl);
        vuint32m4_t vparent = __riscv_vadd_vx_u32m4(vid, (unsigned int)i, vl);
        __riscv_vse32_v_u32m4((unsigned int *)(parent + i), vparent, vl);
        vint32m4_t vsize = __riscv_vmv_v_x_i32m4(1, vl);
        __riscv_vse32_v_i32m4(size + i, vsize, vl);
        i += (int)vl;
    }

    long long total_cost = 0;
    for (int e = 0; e < edge_count; ++e) {
        int a = from[e];
        int b = to[e];

        if ((unsigned)a >= (unsigned)node_count || (unsigned)b >= (unsigned)node_count) {
            continue;
        }

        int ra = a;
        while (parent[ra] != ra) {
            parent[ra] = parent[parent[ra]];
            ra = parent[ra];
        }

        int rb = b;
        while (parent[rb] != rb) {
            parent[rb] = parent[parent[rb]];
            rb = parent[rb];
        }

        if (ra != rb) {
            if (size[ra] < size[rb]) {
                int tmp = ra;
                ra = rb;
                rb = tmp;
            }
            parent[rb] = ra;
            size[ra] += size[rb];
            total_cost += (long long)weight[e];
        }
    }

    return total_cost;
}
