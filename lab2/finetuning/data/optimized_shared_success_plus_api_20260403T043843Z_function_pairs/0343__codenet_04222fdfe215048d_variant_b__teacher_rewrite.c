/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0343
 * Dataset record id: teacher::codenet_04222fdfe215048d_variant_b::grounded_direct_v1
 * sample_id: codenet_04222fdfe215048d_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int relax_grid_distances(
    int rows,
    int cols,
    const int cost[rows][cols],
    int src_row,
    int src_col,
    int max_iters,
    int dist[rows][cols]
) {
    const int INF = 1073741823;
    if (rows <= 0 || cols <= 0 || max_iters <= 0 || cost == 0 || dist == 0) return -1;
    if (src_row < 0 || src_row >= rows || src_col < 0 || src_col >= cols) return -1;
    if (cost[src_row][src_col] < 0) return -1;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dist[r][c] = INF;
        }
    }
    dist[src_row][src_col] = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        int changed = 0;

        for (int rb = 0; rb < rows; rb += 4) {
            int r_end = rb + 4;
            if (r_end > rows) r_end = rows;

            for (int cb = 0; cb < cols; cb += 8) {
                int c_end = cb + 8;
                if (c_end > cols) c_end = cols;

                for (int r = rb; r < r_end; ++r) {
                    for (int c = cb; c < c_end; ++c) {
                        int cur = dist[r][c];
                        if (cur == INF) continue;

                        if (r > 0) {
                            int w = cost[r - 1][c];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r - 1][c]) {
                                    dist[r - 1][c] = cand;
                                    changed = 1;
                                }
                            }
                        }
                        if (r + 1 < rows) {
                            int w = cost[r + 1][c];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r + 1][c]) {
                                    dist[r + 1][c] = cand;
                                    changed = 1;
                                }
                            }
                        }
                        if (c > 0) {
                            int w = cost[r][c - 1];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r][c - 1]) {
                                    dist[r][c - 1] = cand;
                                    changed = 1;
                                }
                            }
                        }
                        if (c + 1 < cols) {
                            int w = cost[r][c + 1];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r][c + 1]) {
                                    dist[r][c + 1] = cand;
                                    changed = 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!changed) return iter + 1;
    }

    return max_iters;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_grid_distances(int rows, int cols, const int cost[rows][cols], int src_row, int src_col, int max_iters, int dist[rows][cols])
{
    const int INF = 1073741823;
    if (rows <= 0 || cols <= 0 || max_iters <= 0 || cost == 0 || dist == 0) return -1;
    if (src_row < 0 || src_row >= rows || src_col < 0 || src_col >= cols) return -1;
    if (cost[src_row][src_col] < 0) return -1;

    size_t total = (size_t)rows * (size_t)cols;
    int *distp = &dist[0][0];
    size_t i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1(total - i);
        vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(INF, vl);
        __riscv_vse32_v_i32m1(distp + i, v_inf, vl);
        i += vl;
    }
    dist[src_row][src_col] = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        int changed = 0;

        for (int rb = 0; rb < rows; rb += 4) {
            int r_end = rb + 4;
            if (r_end > rows) r_end = rows;

            for (int cb = 0; cb < cols; cb += 8) {
                int c_end = cb + 8;
                if (c_end > cols) c_end = cols;

                for (int r = rb; r < r_end; ++r) {
                    for (int c = cb; c < c_end; ++c) {
                        int cur = dist[r][c];
                        if (cur == INF) continue;

                        if (r > 0) {
                            int w = cost[r - 1][c];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r - 1][c]) {
                                    dist[r - 1][c] = cand;
                                    changed = 1;
                                }
                            }
                        }

                        if (r + 1 < rows) {
                            int w = cost[r + 1][c];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r + 1][c]) {
                                    dist[r + 1][c] = cand;
                                    changed = 1;
                                }
                            }
                        }

                        if (c > 0) {
                            int w = cost[r][c - 1];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r][c - 1]) {
                                    dist[r][c - 1] = cand;
                                    changed = 1;
                                }
                            }
                        }

                        if (c + 1 < cols) {
                            int w = cost[r][c + 1];
                            if (w >= 0 && cur <= INF - w) {
                                int cand = cur + w;
                                if (cand < dist[r][c + 1]) {
                                    dist[r][c + 1] = cand;
                                    changed = 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!changed) return iter + 1;
    }

    return max_iters;
}
