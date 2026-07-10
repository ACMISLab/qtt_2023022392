/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4162
 * Dataset record id: teacher::codenet_a00e68e238ac53fe_variant_a::grounded_direct_v1
 * sample_id: codenet_a00e68e238ac53fe_variant_a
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
long long prim_like_total_weight(const int *adj, int n, int start, int *parent, int *min_edge, unsigned char *in_tree) {
    const int INF = 0x3f3f3f3f;
    if (!adj || !parent || !min_edge || !in_tree || n <= 0 || start < 0 || start >= n) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        min_edge[i] = INF;
        in_tree[i] = 0;
    }
    min_edge[start] = 0;

    long long total = 0;
    int picked_count = 0;

    for (int iter = 0; iter < n; ++iter) {
        int u = -1;
        int best_w = INF;

        for (int v = 0; v < n; ++v) {
            if (!in_tree[v] && min_edge[v] < best_w) {
                best_w = min_edge[v];
                u = v;
            }
        }

        if (u < 0 || best_w == INF) {
            break;
        }

        in_tree[u] = 1;
        total += best_w;
        ++picked_count;

        const int *row = adj + u * n;
        for (int v = 0; v < n; ++v) {
            int w = row[v];
            if (!in_tree[v] && w > 0 && w < min_edge[v]) {
                min_edge[v] = w;
                parent[v] = u;
            }
        }
    }

    return (picked_count == n) ? total : -2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long prim_like_total_weight(const int *adj, int n, int start, int *parent, int *min_edge, unsigned char *in_tree)
{
    const int INF = 0x3f3f3f3f;
    if (!adj || !parent || !min_edge || !in_tree || n <= 0 || start < 0 || start >= n) {
        return -1;
    }

    int in_tree32[n];
    for (int i = 0; i < n; ++i) {
        parent[i] = -1;
        min_edge[i] = INF;
        in_tree[i] = 0;
        in_tree32[i] = 0;
    }
    min_edge[start] = 0;

    long long total = 0;
    int picked_count = 0;

    for (int iter = 0; iter < n; ++iter) {
        int u = -1;
        int best_w = INF;

        for (int v = 0; v < n; ++v) {
            if (!in_tree32[v] && min_edge[v] < best_w) {
                best_w = min_edge[v];
                u = v;
            }
        }

        if (u < 0 || best_w == INF) {
            break;
        }

        in_tree[u] = 1;
        in_tree32[u] = 1;
        total += (long long)best_w;
        ++picked_count;

        const int *row = adj + u * n;
        for (int v = 0; v < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));

            vint32m1_t wv = __riscv_vle32_v_i32m1((const int32_t *)(row + v), vl);
            vint32m1_t minv = __riscv_vle32_v_i32m1((const int32_t *)(min_edge + v), vl);
            vint32m1_t treev = __riscv_vle32_v_i32m1((const int32_t *)(in_tree32 + v), vl);

            vbool32_t not_in_tree = __riscv_vmseq_vx_i32m1_b32(treev, 0, vl);
            vbool32_t w_pos = __riscv_vmsgt_vx_i32m1_b32(wv, 0, vl);
            vbool32_t w_lt_min = __riscv_vmslt_vv_i32m1_b32(wv, minv, vl);

            vbool32_t upd = __riscv_vmand_mm_b32(not_in_tree, w_pos, vl);
            upd = __riscv_vmand_mm_b32(upd, w_lt_min, vl);

            __riscv_vse32_v_i32m1_m(upd, (int32_t *)(min_edge + v), wv, vl);
            __riscv_vse32_v_i32m1_m(upd, (int32_t *)(parent + v), __riscv_vmv_v_x_i32m1(u, vl), vl);

            v += (int)vl;
        }
    }

    return (picked_count == n) ? total : -2;
}
