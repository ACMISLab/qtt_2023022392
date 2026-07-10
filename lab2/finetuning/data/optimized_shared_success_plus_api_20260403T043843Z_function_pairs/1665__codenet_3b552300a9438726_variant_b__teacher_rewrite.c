/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1665
 * Dataset record id: teacher::codenet_3b552300a9438726_variant_b::grounded_direct_v1
 * sample_id: codenet_3b552300a9438726_variant_b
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
int relax_weighted_grid_block(const int *cost, int rows, int cols, int src_row, int src_col, int *dist) {
    if (!cost || !dist || rows <= 0 || cols <= 0) return 0;
    if (rows > 2147483647 / cols) return 0;

    const int INF = 1000000000;
    const int total = rows * cols;

    for (int i = 0; i < total; ++i) {
        dist[i] = INF;
    }

    if (src_row < 0 || src_row >= rows || src_col < 0 || src_col >= cols) return 0;
    dist[src_row * cols + src_col] = 0;

    const int tile = 8;
    int iterations = 0;

    for (int iter = 0; iter < total - 1; ++iter) {
        int changed = 0;

        for (int br = 0; br < rows; br += tile) {
            int r_end = br + tile;
            if (r_end > rows) r_end = rows;

            for (int bc = 0; bc < cols; bc += tile) {
                int c_end = bc + tile;
                if (c_end > cols) c_end = cols;

                for (int r = br; r < r_end; ++r) {
                    int row_base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        int idx = row_base + c;
                        int best = dist[idx];
                        int w = cost[idx];
                        if (w < 0) w = 0;

                        if (r > 0) {
                            int up = dist[idx - cols];
                            if (up < INF && up <= INF - w && up + w < best) best = up + w;
                        }
                        if (r + 1 < rows) {
                            int down = dist[idx + cols];
                            if (down < INF && down <= INF - w && down + w < best) best = down + w;
                        }
                        if (c > 0) {
                            int left = dist[idx - 1];
                            if (left < INF && left <= INF - w && left + w < best) best = left + w;
                        }
                        if (c + 1 < cols) {
                            int right = dist[idx + 1];
                            if (right < INF && right <= INF - w && right + w < best) best = right + w;
                        }

                        if (best < dist[idx]) {
                            dist[idx] = best;
                            changed = 1;
                        }
                    }
                }
            }
        }

        ++iterations;
        if (!changed) break;
    }

    return iterations;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_weighted_grid_block(const int *cost, int rows, int cols, int src_row, int src_col, int *dist)
{
    if (!cost || !dist || rows <= 0 || cols <= 0) return 0;
    if (rows > 2147483647 / cols) return 0;

    const int INF = 1000000000;
    const int total = rows * cols;

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t v_inf = __riscv_vmv_v_x_i32m1(INF, vl);
        __riscv_vse32_v_i32m1(dist + i, v_inf, vl);
        i += (int)vl;
    }

    if (src_row < 0 || src_row >= rows || src_col < 0 || src_col >= cols) return 0;
    dist[src_row * cols + src_col] = 0;

    const int tile = 8;
    int iterations = 0;

    for (int iter = 0; iter < total - 1; ++iter) {
        int changed = 0;

        for (int br = 0; br < rows; br += tile) {
            int r_end = br + tile;
            if (r_end > rows) r_end = rows;

            for (int bc = 0; bc < cols; bc += tile) {
                int c_end = bc + tile;
                if (c_end > cols) c_end = cols;

                for (int r = br; r < r_end; ++r) {
                    int row_base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        int idx = row_base + c;
                        int best = dist[idx];
                        int w = cost[idx];
                        if (w < 0) w = 0;

                        if (r > 0) {
                            int up = dist[idx - cols];
                            if (up < INF && up <= INF - w && up + w < best) best = up + w;
                        }
                        if (r + 1 < rows) {
                            int down = dist[idx + cols];
                            if (down < INF && down <= INF - w && down + w < best) best = down + w;
                        }
                        if (c > 0) {
                            int left = dist[idx - 1];
                            if (left < INF && left <= INF - w && left + w < best) best = left + w;
                        }
                        if (c + 1 < cols) {
                            int right = dist[idx + 1];
                            if (right < INF && right <= INF - w && right + w < best) best = right + w;
                        }

                        if (best < dist[idx]) {
                            dist[idx] = best;
                            changed = 1;
                        }
                    }
                }
            }
        }

        ++iterations;
        if (!changed) break;
    }

    return iterations;
}
