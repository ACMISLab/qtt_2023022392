/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3357
 * Dataset record id: teacher::codenet_7fd65bbd634fcdbf_variant_b::grounded_direct_v1
 * sample_id: codenet_7fd65bbd634fcdbf_variant_b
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
int relax_grid_costs(int rows, int cols, const int *cost, int src_row, int src_col, int *dist) {
    if (rows <= 0 || cols <= 0 || cost == 0 || dist == 0) {
        return -1;
    }

    long long cells_ll = (long long)rows * (long long)cols;
    if (cells_ll <= 0 || cells_ll > 2147483647LL) {
        return -1;
    }
    int cells = (int)cells_ll;

    const int INF = 0x3f3f3f3f;
    for (int i = 0; i < cells; ++i) {
        dist[i] = INF;
    }

    if (src_row < 0 || src_row >= rows || src_col < 0 || src_col >= cols) {
        return -1;
    }

    int src = src_row * cols + src_col;
    if (cost[src] < 0) {
        return -1;
    }
    dist[src] = 0;

    int passes = 0;
    for (int pass = 0; pass < cells - 1; ++pass) {
        int changed = 0;
        ++passes;

        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                int d = dist[idx];
                if (d == INF || cost[idx] < 0) {
                    continue;
                }

                if (r > 0) {
                    int n = idx - cols;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
                if (r + 1 < rows) {
                    int n = idx + cols;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
                if (c > 0) {
                    int n = idx - 1;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
                if (c + 1 < cols) {
                    int n = idx + 1;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    return passes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_costs(int rows, int cols, const int *cost, int src_row, int src_col, int *dist)
{
    if (rows <= 0 || cols <= 0 || cost == 0 || dist == 0) {
        return -1;
    }

    long long cells_ll = (long long)rows * (long long)cols;
    if (cells_ll <= 0 || cells_ll > 2147483647LL) {
        return -1;
    }
    int cells = (int)cells_ll;

    const int INF = 0x3f3f3f3f;
    int i = 0;
    while (i < cells) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(INF, vl);
        __riscv_vse32_v_i32m1(dist + i, vinf, vl);
        i += (int)vl;
    }

    if (src_row < 0 || src_row >= rows || src_col < 0 || src_col >= cols) {
        return -1;
    }

    int src = src_row * cols + src_col;
    if (cost[src] < 0) {
        return -1;
    }
    dist[src] = 0;

    int passes = 0;
    for (int pass = 0; pass < cells - 1; ++pass) {
        int changed = 0;
        ++passes;

        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int idx = row_base + c;
                int d = dist[idx];
                int cur_cost = cost[idx];
                if (d == INF || cur_cost < 0) {
                    continue;
                }

                if (r > 0) {
                    int n = idx - cols;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
                if (r + 1 < rows) {
                    int n = idx + cols;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
                if (c > 0) {
                    int n = idx - 1;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
                if (c + 1 < cols) {
                    int n = idx + 1;
                    int w = cost[n];
                    if (w >= 0 && d <= INF - w && d + w < dist[n]) {
                        dist[n] = d + w;
                        changed = 1;
                    }
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    return passes;
}
