/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4367
 * Dataset record id: teacher::codenet_a828bc79b22feb38_variant_b::grounded_direct_v1
 * sample_id: codenet_a828bc79b22feb38_variant_b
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
void dijkstra_dense_matrix(const int *weights, int n, int source, int inf, int *dist, int *path)
{
    if (!weights || !dist || !path || n <= 0 || source < 0 || source >= n) {
        return;
    }

    int visited[n];
    int frontier[n];

    int i = 0;
    while (i < n) {
        visited[i] = 0;
        dist[i] = inf;
        path[i] = -1;
        frontier[i] = inf;
        i++;
    }

    dist[source] = 0;
    frontier[source] = 0;

    int no_of_edges = n;
    while (no_of_edges > 0) {
        int u = -1;

        while (1) {
            int best = inf;
            i = 0;
            u = -1;
            while (i < n) {
                if (frontier[i] < best) {
                    best = frontier[i];
                    u = i;
                }
                i++;
            }
            if (u < 0) {
                break;
            }
            if (visited[u] == 0) {
                break;
            }
            frontier[u] = inf;
        }

        if (u < 0 || frontier[u] >= inf) {
            break;
        }

        visited[u] = 1;
        frontier[u] = inf;
        no_of_edges--;

        int v = 0;
        while (v < n) {
            int w = weights[u * n + v];
            if (visited[v] == 0 && w < inf && dist[u] < inf) {
                if (w <= inf - dist[u]) {
                    int candidate = dist[u] + w;
                    if (candidate < dist[v]) {
                        dist[v] = candidate;
                        path[v] = u;
                        frontier[v] = candidate;
                    }
                }
            }
            v++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dijkstra_dense_matrix(const int *weights, int n, int source, int inf, int *dist, int *path)
{
    if (!weights || !dist || !path || n <= 0 || source < 0 || source >= n) {
        return;
    }

    int visited[n];
    int frontier[n];

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(inf, vl);
        vint32m1_t v_neg1 = __riscv_vmv_v_x_i32m1(-1, vl);

        __riscv_vse32_v_i32m1(visited + i, v_zero, vl);
        __riscv_vse32_v_i32m1(dist + i, v_inf, vl);
        __riscv_vse32_v_i32m1(path + i, v_neg1, vl);
        __riscv_vse32_v_i32m1(frontier + i, v_inf, vl);

        i += (int)vl;
    }

    dist[source] = 0;
    frontier[source] = 0;

    int no_of_edges = n;
    while (no_of_edges > 0) {
        int u = -1;

        while (1) {
            int best = inf;
            u = -1;
            for (int i = 0; i < n; ++i) {
                int f = frontier[i];
                if (f < best) {
                    best = f;
                    u = i;
                }
            }

            if (u < 0) {
                break;
            }
            if (visited[u] == 0) {
                break;
            }
            frontier[u] = inf;
        }

        if (u < 0 || frontier[u] >= inf) {
            break;
        }

        visited[u] = 1;
        frontier[u] = inf;
        no_of_edges--;

        int du = dist[u];
        if (du >= inf) {
            continue;
        }
        int limit = inf - du;
        const int *w_row = weights + (size_t)u * (size_t)n;

        for (int v = 0; v < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - v));

            vint32m1_t v_w = __riscv_vle32_v_i32m1(w_row + v, vl);
            vint32m1_t v_dist = __riscv_vle32_v_i32m1(dist + v, vl);
            vint32m1_t v_vis = __riscv_vle32_v_i32m1(visited + v, vl);

            vint32m1_t v_du = __riscv_vmv_v_x_i32m1(du, vl);
            vint32m1_t v_cand = __riscv_vadd_vv_i32m1(v_du, v_w, vl);

            vbool32_t m_vis_nz = __riscv_vmsne_vx_i32m1_b32(v_vis, 0, vl);
            v_cand = __riscv_vmerge_vvm_i32m1(v_cand, v_dist, m_vis_nz, vl);

            vbool32_t m_w_ge_inf = __riscv_vmsge_vx_i32m1_b32(v_w, inf, vl);
            v_cand = __riscv_vmerge_vvm_i32m1(v_cand, v_dist, m_w_ge_inf, vl);

            vbool32_t m_w_gt_lim = __riscv_vmsgt_vx_i32m1_b32(v_w, limit, vl);
            v_cand = __riscv_vmerge_vvm_i32m1(v_cand, v_dist, m_w_gt_lim, vl);

            vbool32_t m_upd = __riscv_vmslt_vv_i32m1_b32(v_cand, v_dist, vl);
            __riscv_vse32_v_i32m1_m(m_upd, dist + v, v_cand, vl);
            __riscv_vse32_v_i32m1_m(m_upd, frontier + v, v_cand, vl);

            vint32m1_t v_u = __riscv_vmv_v_x_i32m1(u, vl);
            __riscv_vse32_v_i32m1_m(m_upd, path + v, v_u, vl);

            v += (int)vl;
        }
    }
}
