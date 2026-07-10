/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1119
 * Dataset record id: teacher::codenet_27a4cbb49de1649c_variant_b::grounded_direct_v1
 * sample_id: codenet_27a4cbb49de1649c_variant_b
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
int build_grid_penalty_map(int n, int block, const int grid[n][n], int penalty_map[n][n]) {
    if (n <= 0 || block <= 0 || (n % block) != 0) {
        return -1;
    }

    int blocks_per_row = n / block;
    int num_blocks = blocks_per_row * blocks_per_row;
    int row_hist[n][n + 1];
    int col_hist[n][n + 1];
    int blk_hist[num_blocks][n + 1];

    for (int i = 0; i < n; ++i) {
        for (int v = 0; v <= n; ++v) {
            row_hist[i][v] = 0;
            col_hist[i][v] = 0;
        }
    }
    for (int b = 0; b < num_blocks; ++b) {
        for (int v = 0; v <= n; ++v) {
            blk_hist[b][v] = 0;
        }
    }

    int total_penalty = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int v = grid[i][j];
            if (v == 0) {
                continue;
            }
            if (v < 1 || v > n) {
                total_penalty += n;
                continue;
            }

            int blk = (i / block) * blocks_per_row + (j / block);
            row_hist[i][v] += 1;
            col_hist[j][v] += 1;
            blk_hist[blk][v] += 1;
        }
    }

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int r0 = (i == 0) ? 0 : i - 1;
            int r1 = (i + 1 < n) ? i + 1 : n - 1;
            int c0 = (j == 0) ? 0 : j - 1;
            int c1 = (j + 1 < n) ? j + 1 : n - 1;

            int local_sum = 0;
            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    local_sum += grid[r][c];
                }
            }

            int v = grid[i][j];
            int dup = 0;
            if (v >= 1 && v <= n) {
                int blk = (i / block) * blocks_per_row + (j / block);
                if (row_hist[i][v] > 1) {
                    dup += row_hist[i][v] - 1;
                }
                if (col_hist[j][v] > 1) {
                    dup += col_hist[j][v] - 1;
                }
                if (blk_hist[blk][v] > 1) {
                    dup += blk_hist[blk][v] - 1;
                }
                total_penalty += dup;
            } else if (v != 0) {
                dup = n;
            }

            int cell_weight = (v >= 1 && v <= n) ? v : (n + 1);
            penalty_map[i][j] = local_sum + dup * cell_weight;
        }
    }

    return total_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_grid_penalty_map(int n, int block, const int grid[n][n], int penalty_map[n][n])
{
    if (n <= 0 || block <= 0 || (n % block) != 0) {
        return -1;
    }

    int blocks_per_row = n / block;
    int num_blocks = blocks_per_row * blocks_per_row;
    int row_hist[n][n + 1];
    int col_hist[n][n + 1];
    int blk_hist[num_blocks][n + 1];

    for (int i = 0; i < n; ++i) {
        for (int v = 0; v <= n; ++v) {
            row_hist[i][v] = 0;
            col_hist[i][v] = 0;
        }
    }
    for (int b = 0; b < num_blocks; ++b) {
        for (int v = 0; v <= n; ++v) {
            blk_hist[b][v] = 0;
        }
    }

    int total_penalty = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int v = grid[i][j];
            if (v == 0) {
                continue;
            }
            if (v < 1 || v > n) {
                total_penalty += n;
                continue;
            }

            int blk = (i / block) * blocks_per_row + (j / block);
            row_hist[i][v] += 1;
            col_hist[j][v] += 1;
            blk_hist[blk][v] += 1;
        }
    }

    for (int i = 0; i < n; ++i) {
        int r0 = (i == 0) ? 0 : i - 1;
        int r1 = (i + 1 < n) ? i + 1 : n - 1;
        int local_sum_row[n];

        if (n == 1) {
            local_sum_row[0] = grid[0][0];
        } else {
            int sum_left = 0;
            for (int r = r0; r <= r1; ++r) {
                sum_left += grid[r][0] + grid[r][1];
            }
            local_sum_row[0] = sum_left;

            if (n > 2) {
                int j = 1;
                while (j < n - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j - 1));
                    vint32m1_t vlocal = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int r = r0; r <= r1; ++r) {
                        const int32_t *base = (const int32_t *)&grid[r][j];
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                        vlocal = __riscv_vadd_vv_i32m1(vlocal, vsum, vl);
                    }

                    __riscv_vse32_v_i32m1((int32_t *)&local_sum_row[j], vlocal, vl);
                    j += (int)vl;
                }
            }

            int sum_right = 0;
            for (int r = r0; r <= r1; ++r) {
                sum_right += grid[r][n - 2] + grid[r][n - 1];
            }
            local_sum_row[n - 1] = sum_right;
        }

        for (int j = 0; j < n; ++j) {
            int v = grid[i][j];
            int dup = 0;

            if (v >= 1 && v <= n) {
                int blk = (i / block) * blocks_per_row + (j / block);
                if (row_hist[i][v] > 1) {
                    dup += row_hist[i][v] - 1;
                }
                if (col_hist[j][v] > 1) {
                    dup += col_hist[j][v] - 1;
                }
                if (blk_hist[blk][v] > 1) {
                    dup += blk_hist[blk][v] - 1;
                }
                total_penalty += dup;
            } else if (v != 0) {
                dup = n;
            }

            int cell_weight = (v >= 1 && v <= n) ? v : (n + 1);
            penalty_map[i][j] = local_sum_row[j] + dup * cell_weight;
        }
    }

    return total_penalty;
}
