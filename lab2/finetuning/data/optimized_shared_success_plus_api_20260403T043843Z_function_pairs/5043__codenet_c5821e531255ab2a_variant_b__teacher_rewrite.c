/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5043
 * Dataset record id: teacher::codenet_c5821e531255ab2a_variant_b::grounded_direct_v1
 * sample_id: codenet_c5821e531255ab2a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int advance_grid_and_accumulate(int rows, int cols, int *grid, int max_value, int *neighbor_sum) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int pivot = -1;

    for (int idx = total - 1; idx >= 0; --idx) {
        int r = idx / cols;
        int c = idx % cols;

        int lower = 0;
        if (r > 0) {
            int up = grid[(r - 1) * cols + c];
            if (up > lower) {
                lower = up;
            }
        }
        if (c > 0) {
            int left = grid[r * cols + (c - 1)];
            if (left > lower) {
                lower = left;
            }
        }

        int remaining = total - idx - 1;
        int upper = max_value - remaining;

        if (grid[idx] < upper && grid[idx] + 1 >= lower) {
            pivot = idx;
            break;
        }
    }

    if (pivot < 0) {
        return 0;
    }

    grid[pivot] += 1;

    for (int k = pivot + 1; k < total; ++k) {
        int r = k / cols;
        int c = k % cols;

        int lower = grid[k - 1];
        if (r > 0) {
            int up = grid[(r - 1) * cols + c];
            if (up > lower) {
                lower = up;
            }
        }
        grid[k] = lower;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += grid[rr_base + cc];
                }
            }
            neighbor_sum[row_base + c] = sum;
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int advance_grid_and_accumulate(int rows, int cols, int *grid, int max_value, int *neighbor_sum)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int pivot = -1;

    for (int idx = total - 1; idx >= 0; --idx) {
        int r = idx / cols;
        int c = idx % cols;

        int lower = 0;
        if (r > 0) {
            int up = grid[(r - 1) * cols + c];
            if (up > lower) {
                lower = up;
            }
        }
        if (c > 0) {
            int left = grid[r * cols + (c - 1)];
            if (left > lower) {
                lower = left;
            }
        }

        int remaining = total - idx - 1;
        int upper = max_value - remaining;

        if (grid[idx] < upper && grid[idx] + 1 >= lower) {
            pivot = idx;
            break;
        }
    }

    if (pivot < 0) {
        return 0;
    }

    grid[pivot] += 1;

    for (int k = pivot + 1; k < total; ++k) {
        int r = k / cols;
        int c = k % cols;

        int lower = grid[k - 1];
        if (r > 0) {
            int up = grid[(r - 1) * cols + c];
            if (up > lower) {
                lower = up;
            }
        }
        grid[k] = lower;
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int rr_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += grid[rr_base + cc];
                    }
                }
                neighbor_sum[row_base + c] = sum;
            }
        }
        return 1;
    }

    {
        int r = 0;
        int row_base = 0;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += grid[rr_base + cc];
                }
            }
            neighbor_sum[row_base + c] = sum;
        }
    }

    {
        int r = rows - 1;
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += grid[rr_base + cc];
                }
            }
            neighbor_sum[row_base + c] = sum;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        const int *up_row = grid + (r - 1) * cols;
        const int *md_row = grid + r * cols;
        const int *dn_row = grid + (r + 1) * cols;

        {
            int c = 0;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += grid[rr_base + cc];
                }
            }
            neighbor_sum[row_base + c] = sum;
        }

        {
            int c = cols - 1;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                int rr_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += grid[rr_base + cc];
                }
            }
            neighbor_sum[row_base + c] = sum;
        }

        int c = 1;
        int interior_end = cols - 1;
        while (c < interior_end) {
            int remaining = interior_end - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int *up_l = up_row + (c - 1);
            const int *md_l = md_row + (c - 1);
            const int *dn_l = dn_row + (c - 1);

            vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t v;

            v = __riscv_vle32_v_i32m1(up_l, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
            v = __riscv_vle32_v_i32m1(up_l + 1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
            v = __riscv_vle32_v_i32m1(up_l + 2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);

            v = __riscv_vle32_v_i32m1(md_l, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
            v = __riscv_vle32_v_i32m1(md_l + 1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
            v = __riscv_vle32_v_i32m1(md_l + 2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);

            v = __riscv_vle32_v_i32m1(dn_l, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
            v = __riscv_vle32_v_i32m1(dn_l + 1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);
            v = __riscv_vle32_v_i32m1(dn_l + 2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v, vl);

            __riscv_vse32_v_i32m1(neighbor_sum + row_base + c, sumv, vl);
            c += (int)vl;
        }
    }

    return 1;
}
