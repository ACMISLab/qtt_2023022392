/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2497
 * Dataset record id: teacher::codenet_5a841ee977bb6608_variant_b::grounded_direct_v1
 * sample_id: codenet_5a841ee977bb6608_variant_b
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
int score_dense_valid_blocks(const int *grid, int rows, int cols,
                             const int *values, int values_count,
                             int *value_set, int value_set_size,
                             int *dp, int *neighborhood_sum) {
    if (!grid || !values || !value_set || !dp || rows <= 0 || cols <= 0 || value_set_size <= 0) {
        return 0;
    }

    for (int i = 0; i < value_set_size; ++i) {
        value_set[i] = 0;
    }

    for (int i = 0; i < values_count; ++i) {
        int v = values[i];
        if (v >= 0 && v < value_set_size) {
            value_set[v] = 1;
        }
    }

    int best_score = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int cell = grid[idx];
            int in_set = (cell >= 0 && cell < value_set_size && value_set[cell] != 0);

            if (in_set) {
                if (r == 0 || c == 0) {
                    dp[idx] = 1;
                } else {
                    int top = dp[(r - 1) * cols + c];
                    int left = dp[r * cols + (c - 1)];
                    int diag = dp[(r - 1) * cols + (c - 1)];
                    int m = top < left ? top : left;
                    if (diag < m) {
                        m = diag;
                    }
                    dp[idx] = m + 1;
                }
            } else {
                dp[idx] = 0;
            }

            int local = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    local += grid[rr * cols + cc];
                }
            }

            if (neighborhood_sum) {
                neighborhood_sum[idx] = local;
            }

            if (dp[idx] > 0) {
                int score = dp[idx] * local;
                if (score > best_score) {
                    best_score = score;
                }
            }
        }
    }

    return best_score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_dense_valid_blocks(const int *grid, int rows, int cols, const int *values, int values_count, int *value_set, int value_set_size, int *dp, int *neighborhood_sum)
{
    if (!grid || !values || !value_set || !dp || rows <= 0 || cols <= 0 || value_set_size <= 0) {
        return 0;
    }

    for (int i = 0; i < value_set_size;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(value_set_size - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(value_set + i, vz, vl);
        i += (int)vl;
    }

    for (int i = 0; i < values_count; ++i) {
        int v = values[i];
        if (v >= 0 && v < value_set_size) {
            value_set[v] = 1;
        }
    }

    int best_score = 0;

    for (int r = 0; r < rows; ++r) {
        const int row_off = r * cols;
        int *dp_row = dp + row_off;
        int *local_row = neighborhood_sum ? (neighborhood_sum + row_off) : dp_row;

        if (rows >= 3 && cols >= 3 && r > 0 && r < rows - 1) {
            const int cols_m1 = cols - 1;
            const int cols_m2 = cols - 2;
            const int *row_m1 = grid + (r - 1) * cols;
            const int *row_0 = grid + r * cols;
            const int *row_p1 = grid + (r + 1) * cols;

            local_row[0] =
                row_m1[0] + row_m1[1] + row_0[0] + row_0[1] + row_p1[0] + row_p1[1];

            for (int c = 1; c < cols_m1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols_m1 - c));

                vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);

                vint32m1_t d0 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
                vint32m1_t d1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                vint32m1_t d2 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

                vint32m1_t s0 = __riscv_vadd_vv_i32m1(a0, a1, vl);
                s0 = __riscv_vadd_vv_i32m1(s0, a2, vl);
                vint32m1_t s1 = __riscv_vadd_vv_i32m1(b0, b1, vl);
                s1 = __riscv_vadd_vv_i32m1(s1, b2, vl);
                vint32m1_t s2 = __riscv_vadd_vv_i32m1(d0, d1, vl);
                s2 = __riscv_vadd_vv_i32m1(s2, d2, vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(s0, s1, vl);
                s = __riscv_vadd_vv_i32m1(s, s2, vl);

                __riscv_vse32_v_i32m1(local_row + c, s, vl);
                c += (int)vl;
            }

            local_row[cols_m1] = row_m1[cols_m2] + row_m1[cols_m1] + row_0[cols_m2] +
                                 row_0[cols_m1] + row_p1[cols_m2] + row_p1[cols_m1];
        } else {
            for (int c = 0; c < cols; ++c) {
                int local = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        local += grid[rr * cols + cc];
                    }
                }
                local_row[c] = local;
            }
        }

        const int *grid_row = grid + row_off;
        const int *value_set_base = value_set;
        const int *dp_row_m1 = (r > 0) ? (dp + (r - 1) * cols) : 0;

        for (int c = 0; c < cols; ++c) {
            int cell = grid_row[c];
            int in_set = (cell >= 0 && cell < value_set_size && value_set[cell] != 0);

            int local = local_row[c];

            if (in_set) {
                if (r == 0 || c == 0) {
                    dp_row[c] = 1;
                } else {
                    int top = dp_row_m1[c];
                    int left = dp_row[c - 1];
                    int diag = dp_row_m1[c - 1];
                    int m = top < left ? top : left;
                    if (diag < m) {
                        m = diag;
                    }
                    dp_row[c] = m + 1;
                }
            } else {
                dp_row[c] = 0;
            }

            if (dp_row[c] > 0) {
                int score = dp_row[c] * local;
                if (score > best_score) {
                    best_score = score;
                }
            }
        }
    }

    return best_score;
}
