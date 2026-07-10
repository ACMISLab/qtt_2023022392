/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1041
 * Dataset record id: teacher::codenet_24f27c7c15193947_variant_b::grounded_direct_v1
 * sample_id: codenet_24f27c7c15193947_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int build_blocked_neighbor_tree(
    int n,
    const int graph[n][n],
    int root,
    int block_size,
    int parent[n],
    int edge_score[n][n])
{
    if (n <= 0 || root < 0 || root >= n) {
        return -1;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    int best[n];
    unsigned char chosen[n];
    int total = 0;

    for (int i = 0; i < n; ++i) {
        best[i] = 2147483647;
        chosen[i] = 0;
        parent[i] = -1;
        for (int j = 0; j < n; ++j) {
            edge_score[i][j] = 0;
        }
    }
    best[root] = 0;

    for (int step = 0; step < n; ++step) {
        int u = -1;
        int min_value = 2147483647;

        for (int i = 0; i < n; ++i) {
            if (!chosen[i] && best[i] < min_value) {
                min_value = best[i];
                u = i;
            }
        }
        if (u < 0) {
            break;
        }

        chosen[u] = 1;
        if (step > 0) {
            total += best[u];
        }

        for (int b = 0; b < n; b += block_size) {
            int end = b + block_size;
            if (end > n) {
                end = n;
            }

            const int *u_row = graph[u];
            for (int v = b; v < end; ++v) {
                if (chosen[v] || v == u) {
                    continue;
                }

                int raw = *(u_row + v);
                int r0 = (u > 0) ? (u - 1) : u;
                int r1 = (u + 1 < n) ? (u + 1) : u;
                int c0 = (v > 0) ? (v - 1) : v;
                int c1 = (v + 1 < n) ? (v + 1) : v;

                int neighborhood_sum = 0;
                int neighborhood_count = 0;
                for (int r = r0; r <= r1; ++r) {
                    const int *row_ptr = graph[r];
                    for (int c = c0; c <= c1; ++c) {
                        neighborhood_sum += *(row_ptr + c);
                        ++neighborhood_count;
                    }
                }

                int neighborhood_avg = neighborhood_sum / neighborhood_count;
                int candidate = raw + neighborhood_avg / 4;
                edge_score[u][v] = candidate;

                if (candidate < best[v]) {
                    best[v] = candidate;
                    parent[v] = u;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_blocked_neighbor_tree(int n, const int graph[n][n], int root, int block_size, int parent[n], int edge_score[n][n])
{
    if (n <= 0 || root < 0 || root >= n) {
        return -1;
    }
    if (block_size < 1) {
        block_size = 1;
    }

    int best[n];
    unsigned char chosen[n];
    int total = 0;

    for (int i = 0; i < n; ++i) {
        best[i] = 2147483647;
        chosen[i] = 0;
        parent[i] = -1;

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&edge_score[i][j], vz, vl);
            j += (int)vl;
        }
    }
    best[root] = 0;

    for (int step = 0; step < n; ++step) {
        int u = -1;
        int min_value = 2147483647;

        for (int i = 0; i < n; ++i) {
            if (!chosen[i] && best[i] < min_value) {
                min_value = best[i];
                u = i;
            }
        }
        if (u < 0) {
            break;
        }

        chosen[u] = 1;
        if (step > 0) {
            total += best[u];
        }

        const int *u_row = graph[u];
        for (int b = 0; b < n; b += block_size) {
            int end = b + block_size;
            if (end > n) {
                end = n;
            }

            for (int v = b; v < end; ++v) {
                if (chosen[v] || v == u) {
                    continue;
                }

                int raw = u_row[v];
                int r0 = (u > 0) ? (u - 1) : u;
                int r1 = (u + 1 < n) ? (u + 1) : u;
                int c0 = (v > 0) ? (v - 1) : v;
                int c1 = (v + 1 < n) ? (v + 1) : v;

                int neighborhood_sum = 0;
                int neighborhood_count = 0;
                for (int r = r0; r <= r1; ++r) {
                    const int *row_ptr = graph[r];
                    for (int c = c0; c <= c1; ++c) {
                        neighborhood_sum += row_ptr[c];
                        ++neighborhood_count;
                    }
                }

                int neighborhood_avg = neighborhood_sum / neighborhood_count;
                int candidate = raw + neighborhood_avg / 4;
                edge_score[u][v] = candidate;

                if (candidate < best[v]) {
                    best[v] = candidate;
                    parent[v] = u;
                }
            }
        }
    }

    return total;
}
