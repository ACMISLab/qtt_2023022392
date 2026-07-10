/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5229
 * Dataset record id: teacher::codenet_cef86ceae332f8d3_variant_b::grounded_direct_v1
 * sample_id: codenet_cef86ceae332f8d3_variant_b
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
int propagate_grid_costs(const int *grid_cost, int rows, int cols, int src_r, int src_c, int max_iters, int *dist_out)
{
    const int INF = 0x3f3f3f3f;
    if (grid_cost == 0 || dist_out == 0 || rows <= 0 || cols <= 0 || max_iters <= 0) return -1;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return -1;

    int total = rows * cols;
    for (int i = 0; i < total; ++i) dist_out[i] = INF;
    dist_out[src_r * cols + src_c] = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        int changed = 0;

        for (int rb = 0; rb < rows; rb += 4) {
            int r_end = rb + 4;
            if (r_end > rows) r_end = rows;

            for (int cb = 0; cb < cols; cb += 8) {
                int c_end = cb + 8;
                if (c_end > cols) c_end = cols;

                for (int r = rb; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = cb; c < c_end; ++c) {
                        int idx = base + c;
                        int w = grid_cost[idx];
                        int best = dist_out[idx];

                        if (r > 0) {
                            int d = dist_out[idx - cols];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }
                        if (r + 1 < rows) {
                            int d = dist_out[idx + cols];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }
                        if (c > 0) {
                            int d = dist_out[idx - 1];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }
                        if (c + 1 < cols) {
                            int d = dist_out[idx + 1];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }

                        if (best < dist_out[idx]) {
                            dist_out[idx] = best;
                            changed = 1;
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
int propagate_grid_costs(const int *grid_cost, int rows, int cols, int src_r, int src_c, int max_iters, int *dist_out)
{
    const int INF = 0x3f3f3f3f;
    if (grid_cost == 0 || dist_out == 0 || rows <= 0 || cols <= 0 || max_iters <= 0) return -1;
    if (src_r < 0 || src_r >= rows || src_c < 0 || src_c >= cols) return -1;

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t inf_vec = __riscv_vmv_v_x_i32m1(INF, vl);
        __riscv_vse32_v_i32m1(dist_out + i, inf_vec, vl);
        i += (int)vl;
    }
    dist_out[src_r * cols + src_c] = 0;

    for (int iter = 0; iter < max_iters; ++iter) {
        int changed = 0;

        for (int rb = 0; rb < rows; rb += 4) {
            int r_end = rb + 4;
            if (r_end > rows) r_end = rows;

            for (int cb = 0; cb < cols; cb += 8) {
                int c_end = cb + 8;
                if (c_end > cols) c_end = cols;

                for (int r = rb; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = cb; c < c_end; ++c) {
                        int idx = base + c;
                        int w = grid_cost[idx];
                        int best = dist_out[idx];

                        if (r > 0) {
                            int d = dist_out[idx - cols];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }
                        if (r + 1 < rows) {
                            int d = dist_out[idx + cols];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }
                        if (c > 0) {
                            int d = dist_out[idx - 1];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }
                        if (c + 1 < cols) {
                            int d = dist_out[idx + 1];
                            if (d != INF) {
                                long long cand = (long long)d + (long long)w;
                                if (cand < (long long)best && cand > -2147483647LL && cand < (long long)INF) best = (int)cand;
                            }
                        }

                        if (best < dist_out[idx]) {
                            dist_out[idx] = best;
                            changed = 1;
                        }
                    }
                }
            }
        }

        if (!changed) return iter + 1;
    }

    return max_iters;
}
