/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1770
 * Dataset record id: teacher::codenet_3f2ac5338bb2a79b_variant_b::grounded_direct_v1
 * sample_id: codenet_3f2ac5338bb2a79b_variant_b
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
void accumulate_stride_neighborhood(const int *grid, int rows, int cols, int *mark, int *neighbor_sum) {
    if (grid == 0 || mark == 0 || neighbor_sum == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            mark[row_base + c] = 0;
            neighbor_sum[row_base + c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int step = grid[idx];

            if (step < 2) {
                continue;
            }

            if (mark[idx] == 0) {
                mark[idx] = 1;

                for (int cc = c + step; cc < cols; cc += step) {
                    mark[r * cols + cc] += 1;
                }

                for (int rr = r + step; rr < rows; rr += step) {
                    mark[rr * cols + c] += 1;
                }

                for (int rr = r + step, cc = c + step; rr < rows && cc < cols; rr += step, cc += step) {
                    mark[rr * cols + cc] += 1;
                }
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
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
                    sum += mark[rr * cols + cc];
                }
            }
            neighbor_sum[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_stride_neighborhood(const int *grid, int rows, int cols, int *mark, int *neighbor_sum)
{
    if (grid == 0 || mark == 0 || neighbor_sum == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(mark + row_base + c, z, vl);
            __riscv_vse32_v_i32m1(neighbor_sum + row_base + c, z, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int step = grid[idx];

            if (step < 2) {
                continue;
            }

            if (mark[idx] == 0) {
                mark[idx] = 1;

                for (int cc = c + step; cc < cols; cc += step) {
                    mark[row_base + cc] += 1;
                }

                for (int rr = r + step; rr < rows; rr += step) {
                    mark[rr * cols + c] += 1;
                }

                for (int rr = r + step, cc = c + step; rr < rows && cc < cols; rr += step, cc += step) {
                    mark[rr * cols + cc] += 1;
                }
            }
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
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
                        sum += mark[rr * cols + cc];
                    }
                }
                neighbor_sum[r * cols + c] = sum;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int sum_top = 0;
        for (int dr = 0; dr <= 1; ++dr) {
            int rr = dr;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc >= 0 && cc < cols) {
                    sum_top += mark[rr * cols + cc];
                }
            }
        }
        neighbor_sum[c] = sum_top;

        int sum_bottom = 0;
        for (int dr = -1; dr <= 0; ++dr) {
            int rr = (rows - 1) + dr;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc >= 0 && cc < cols) {
                    sum_bottom += mark[rr * cols + cc];
                }
            }
        }
        neighbor_sum[(rows - 1) * cols + c] = sum_bottom;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int sum_left = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            for (int dc = 0; dc <= 1; ++dc) {
                int cc = dc;
                sum_left += mark[rr * cols + cc];
            }
        }
        neighbor_sum[r * cols] = sum_left;

        int sum_right = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            for (int dc = -1; dc <= 0; ++dc) {
                int cc = (cols - 1) + dc;
                sum_right += mark[rr * cols + cc];
            }
        }
        neighbor_sum[r * cols + (cols - 1)] = sum_right;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int row_above = (r - 1) * cols;
        int row_cur = r * cols;
        int row_below = (r + 1) * cols;
        int c = 1;
        while (c < cols - 1) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)((cols - 1) - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1(mark + row_above + c - 1, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(mark + row_above + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(mark + row_above + c + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(mark + row_cur + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(mark + row_cur + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(mark + row_cur + c + 1, vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1(mark + row_below + c - 1, vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1(mark + row_below + c, vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1(mark + row_below + c + 1, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(a0, a1, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, a2, vl);

            vint32m1_t s1 = __riscv_vadd_vv_i32m1(b0, b1, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, b2, vl);

            vint32m1_t s2 = __riscv_vadd_vv_i32m1(d0, d1, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, d2, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s2, vl);

            __riscv_vse32_v_i32m1(neighbor_sum + row_cur + c, sum, vl);
            c += (int)vl;
        }
    }
}
