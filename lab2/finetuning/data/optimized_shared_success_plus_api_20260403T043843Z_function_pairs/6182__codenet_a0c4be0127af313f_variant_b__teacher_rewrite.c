/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6182
 * Dataset record id: teacher::codenet_a0c4be0127af313f_variant_b::whitelist_strict_v1
 * sample_id: codenet_a0c4be0127af313f_variant_b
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
int min_block_smooth_path(int rows, int cols, const int *grid, int *dp, int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0 || grid == 0 || dp == 0) {
        return -1;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int neighborhood_sum = 0;
                    int neighborhood_count = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            neighborhood_sum += grid[rr * cols + cc];
                            ++neighborhood_count;
                        }
                    }

                    int local_cost = grid[r * cols + c] + neighborhood_sum / neighborhood_count;
                    int idx = r * cols + c;

                    if (r == 0 && c == 0) {
                        dp[idx] = local_cost;
                    } else {
                        int best = 2147483647;

                        if (r > 0) {
                            int up = dp[(r - 1) * cols + c];
                            if (up < best) {
                                best = up;
                            }
                        }
                        if (c > 0) {
                            int left = dp[r * cols + (c - 1)];
                            if (left < best) {
                                best = left;
                            }
                        }
                        if (r > 0 && c > 0) {
                            int diag = dp[(r - 1) * cols + (c - 1)];
                            if (diag < best) {
                                best = diag;
                            }
                        }

                        dp[idx] = best + local_cost;
                    }
                }
            }
        }
    }

    return dp[(rows - 1) * cols + (cols - 1)];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_block_smooth_path(int rows, int cols, const int *grid, int *dp, int block_h, int block_w)
{
    if (rows <= 0 || cols <= 0 || grid == 0 || dp == 0) {
        return -1;
    }
    if (block_h <= 0) {
        block_h = rows;
    }
    if (block_w <= 0) {
        block_w = cols;
    }

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int row_base = r * cols;

                if (r > 0 && r + 1 < rows) {
                    int interior_start = bc < 1 ? 1 : bc;
                    int interior_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                    for (int c = bc; c < interior_start; ++c) {
                        int neighborhood_sum = 0;
                        int neighborhood_count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                neighborhood_sum += grid[rr * cols + cc];
                                ++neighborhood_count;
                            }
                        }
                        dp[row_base + c] = grid[row_base + c] + neighborhood_sum / neighborhood_count;
                    }

                    int c = interior_start;
                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        const int32_t *p0m1 = (const int32_t *)(grid + (r - 1) * cols + (c - 1));
                        const int32_t *p00 = (const int32_t *)(grid + (r - 1) * cols + c);
                        const int32_t *p0p1 = (const int32_t *)(grid + (r - 1) * cols + (c + 1));
                        const int32_t *p1m1 = (const int32_t *)(grid + r * cols + (c - 1));
                        const int32_t *p10 = (const int32_t *)(grid + r * cols + c);
                        const int32_t *p1p1 = (const int32_t *)(grid + r * cols + (c + 1));
                        const int32_t *p2m1 = (const int32_t *)(grid + (r + 1) * cols + (c - 1));
                        const int32_t *p20 = (const int32_t *)(grid + (r + 1) * cols + c);
                        const int32_t *p2p1 = (const int32_t *)(grid + (r + 1) * cols + (c + 1));

                        vint32m1_t vcenter = __riscv_vle32_v_i32m1(p10, vl);
                        vint32m1_t vsum = __riscv_vle32_v_i32m1(p0m1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p00, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p0p1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p1m1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vcenter, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p1p1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p2m1, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p20, vl), vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(p2p1, vl), vl);

                        vint32m1_t sign = __riscv_vsra_vx_i32m1(vsum, 31, vl);
                        vint32m1_t vabs = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vsum, sign, vl), sign, vl);

                        vuint32m1_t vabs_u = __riscv_vreinterpret_v_i32m1_u32m1(vabs);
                        vuint64m2_t prod = __riscv_vwmulu_vx_u64m2(vabs_u, 0x38E38E39u, vl);
                        vuint64m2_t q64 = __riscv_vsrl_vx_u64m2(prod, 33, vl);
                        vuint32m1_t q_u = __riscv_vnsrl_wx_u32m1(q64, 0, vl);
                        vint32m1_t q = __riscv_vreinterpret_v_u32m1_i32m1(q_u);
                        vint32m1_t div9 = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(q, sign, vl), sign, vl);

                        vint32m1_t vlocal = __riscv_vadd_vv_i32m1(vcenter, div9, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dp + row_base + c), vlocal, vl);

                        c += (int)vl;
                    }

                    for (int cc = interior_end; cc < c_end; ++cc) {
                        int neighborhood_sum = 0;
                        int neighborhood_count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int ccc = cc + dc;
                                if (ccc < 0 || ccc >= cols) {
                                    continue;
                                }
                                neighborhood_sum += grid[rr * cols + ccc];
                                ++neighborhood_count;
                            }
                        }
                        dp[row_base + cc] = grid[row_base + cc] + neighborhood_sum / neighborhood_count;
                    }
                } else {
                    for (int c = bc; c < c_end; ++c) {
                        int neighborhood_sum = 0;
                        int neighborhood_count = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                neighborhood_sum += grid[rr * cols + cc];
                                ++neighborhood_count;
                            }
                        }
                        dp[row_base + c] = grid[row_base + c] + neighborhood_sum / neighborhood_count;
                    }
                }

                for (int c = bc; c < c_end; ++c) {
                    int idx = row_base + c;
                    int local_cost = dp[idx];

                    if (r == 0 && c == 0) {
                        dp[idx] = local_cost;
                    } else {
                        int best = 2147483647;

                        if (r > 0) {
                            int up = dp[(r - 1) * cols + c];
                            if (up < best) {
                                best = up;
                            }
                        }
                        if (c > 0) {
                            int left = dp[row_base + (c - 1)];
                            if (left < best) {
                                best = left;
                            }
                        }
                        if (r > 0 && c > 0) {
                            int diag = dp[(r - 1) * cols + (c - 1)];
                            if (diag < best) {
                                best = diag;
                            }
                        }

                        dp[idx] = best + local_cost;
                    }
                }
            }
        }
    }

    return dp[(rows - 1) * cols + (cols - 1)];
}
