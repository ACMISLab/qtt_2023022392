/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4784
 * Dataset record id: teacher::codenet_ba32f19084a7823e_variant_a::grounded_direct_v1
 * sample_id: codenet_ba32f19084a7823e_variant_a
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
int fuse_edges_with_stride(const int *edges, int edge_count, int node_count, int *parent, int stride)
{
    int step = stride > 0 ? stride : 1;
    int merged = 0;

    for (int i = 0; i < node_count; ++i) {
        parent[i] = i;
    }

    for (int e = 0; e < edge_count; e += step) {
        int u = edges[2 * e];
        int v = edges[2 * e + 1];

        if (u >= 0 && u < node_count && v >= 0 && v < node_count) {
            int pu = u;
            int pv = v;

            while (pu != parent[pu]) {
                pu = parent[pu];
            }
            while (pv != parent[pv]) {
                pv = parent[pv];
            }

            if (pu != pv) {
                if (pu < pv) {
                    parent[pv] = pu;
                } else {
                    parent[pu] = pv;
                }
                merged += 1;
            }
        }
    }

    for (int i = 0; i < node_count; ++i) {
        int p = i;
        while (p != parent[p]) {
            p = parent[p];
        }
        parent[i] = p;
    }

    return merged;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_edges_with_stride(const int *edges, int edge_count, int node_count, int *parent, int stride)
{
    int step = stride > 0 ? stride : 1;
    int merged = 0;

    for (int i = 0; i < node_count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(node_count - i));
        vuint32m1_t vidx = __riscv_vid_v_u32m1(vl);
        vidx = __riscv_vadd_vx_u32m1(vidx, (unsigned)i, vl);
        __riscv_vse32_v_u32m1((unsigned int *)(parent + i), vidx, vl);
        i += (int)vl;
    }

    for (int e = 0; e < edge_count; e += step) {
        int u = edges[2 * e];
        int v = edges[2 * e + 1];

        if (u >= 0 && u < node_count && v >= 0 && v < node_count) {
            int pu = u;
            int pv = v;

            while (pu != parent[pu]) {
                pu = parent[pu];
            }
            while (pv != parent[pv]) {
                pv = parent[pv];
            }

            if (pu != pv) {
                if (pu < pv) {
                    parent[pv] = pu;
                } else {
                    parent[pu] = pv;
                }
                merged += 1;
            }
        }
    }

    for (int i = 0; i < node_count; ++i) {
        int p = i;
        while (p != parent[p]) {
            p = parent[p];
        }
        parent[i] = p;
    }

    return merged;
}
