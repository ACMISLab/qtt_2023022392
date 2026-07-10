/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5239
 * Dataset record id: teacher::codenet_cf83025b48f24717_variant_a::grounded_direct_v1
 * sample_id: codenet_cf83025b48f24717_variant_a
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
int bfs_path_check_flat(const unsigned char *adj, int nV, int src, int dest, int *parent, int *queue, int *scanned_edges) {
    if (!adj || !parent || !queue || nV <= 0) return 0;
    if (src < 0 || src >= nV || dest < 0 || dest >= nV) return 0;

    for (int i = 0; i < nV; ++i) {
        parent[i] = -1;
    }

    int head = 0;
    int tail = 0;
    int scans = 0;

    queue[tail++] = src;
    parent[src] = src;

    while (head < tail) {
        int v = queue[head++];
        int row_offset = v * nV;

        for (int w = 0; w < nV; ++w) {
            unsigned char has_edge = adj[row_offset + w];
            scans += (has_edge != 0);

            if (has_edge && parent[w] == -1) {
                parent[w] = v;
                if (w == dest) {
                    if (scanned_edges) *scanned_edges = scans;
                    return 1;
                }
                queue[tail++] = w;
            }
        }
    }

    if (scanned_edges) *scanned_edges = scans;
    return src == dest;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_path_check_flat(const unsigned char *adj, int nV, int src, int dest, int *parent, int *queue, int *scanned_edges)
{
    if (!adj || !parent || !queue || nV <= 0) return 0;
    if (src < 0 || src >= nV || dest < 0 || dest >= nV) return 0;

    for (int i = 0; i < nV; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nV - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(parent + i), vneg1, vl);
        i += (int)vl;
    }

    int head = 0;
    int tail = 0;
    int scans = 0;

    queue[tail++] = src;
    parent[src] = src;

    while (head < tail) {
        int v = queue[head++];
        int row_offset = v * nV;

        for (int w = 0; w < nV; ++w) {
            unsigned char has_edge = adj[row_offset + w];
            scans += (has_edge != 0);

            if (has_edge && parent[w] == -1) {
                parent[w] = v;
                if (w == dest) {
                    if (scanned_edges) *scanned_edges = scans;
                    return 1;
                }
                queue[tail++] = w;
            }
        }
    }

    if (scanned_edges) *scanned_edges = scans;
    return src == dest;
}
