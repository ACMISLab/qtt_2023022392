/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7065
 * Dataset record id: teacher::codenet_bf4492fd04f43f30_variant_b::grounded_direct_v1
 * sample_id: codenet_bf4492fd04f43f30_variant_b
 * split: val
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
long long sample_grid_accumulate(const int *grid, int rows, int cols, int stride, int d) {
    if (!grid || rows <= 0 || cols <= 0 || stride < cols || d <= 0) {
        return 0;
    }

    int n_row = rows / d;
    int n_col = cols / d;
    int has_tail = (rows % d != 0) || (cols % d != 0);
    long long ret = 0;

    for (int bi = 1; bi < n_row; ++bi) {
        int r = bi * d;
        for (int bj = 1; bj < n_col; ++bj) {
            int c = bj * d;
            long long neighborhood_sum = 0;
            int count = 0;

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
                    neighborhood_sum += grid[rr * stride + cc];
                    ++count;
                }
            }

            if (count > 0) {
                ret += (long long)d * neighborhood_sum / count;
            }
        }
    }

    if (has_tail) {
        int r0 = rows - d;
        int c0 = cols - d;
        if (r0 < 0) {
            r0 = 0;
        }
        if (c0 < 0) {
            c0 = 0;
        }

        long long tail_sum = 0;
        int tail_count = 0;
        for (int r = r0; r < rows; ++r) {
            for (int c = c0; c < cols; ++c) {
                tail_sum += grid[r * stride + c];
                ++tail_count;
            }
        }

        if (tail_count > 0) {
            ret += (long long)d * tail_sum / tail_count;
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sample_grid_accumulate(const int *grid, int rows, int cols, int stride, int d)
{
    if (!grid || rows <= 0 || cols <= 0 || stride < cols || d <= 0) {
        return 0;
    }

    int n_row = rows / d;
    int n_col = cols / d;
    int has_tail = (rows % d != 0) || (cols % d != 0);
    long long ret = 0;

    if (d > 1) {
        for (int bi = 1; bi < n_row; ++bi) {
            int r = bi * d;
            const int *row_m1 = grid + (r - 1) * stride;
            const int *row_0 = grid + r * stride;
            const int *row_p1 = grid + (r + 1) * stride;

            for (int bj = 1; bj < n_col; ++bj) {
                int c = bj * d;
                long long neighborhood_sum =
                    (long long)row_m1[c - 1] + (long long)row_m1[c] + (long long)row_m1[c + 1] +
                    (long long)row_0[c - 1] + (long long)row_0[c] + (long long)row_0[c + 1] +
                    (long long)row_p1[c - 1] + (long long)row_p1[c] + (long long)row_p1[c + 1];
                ret += (long long)d * neighborhood_sum / 9LL;
            }
        }
    } else {
        for (int bi = 1; bi < n_row; ++bi) {
            int r = bi * d;
            for (int bj = 1; bj < n_col; ++bj) {
                int c = bj * d;
                long long neighborhood_sum = 0;
                int count = 0;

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
                        neighborhood_sum += grid[rr * stride + cc];
                        ++count;
                    }
                }

                if (count > 0) {
                    ret += (long long)d * neighborhood_sum / count;
                }
            }
        }
    }

    if (has_tail) {
        int r0 = rows - d;
        int c0 = cols - d;
        if (r0 < 0) {
            r0 = 0;
        }
        if (c0 < 0) {
            c0 = 0;
        }

        int tail_rows = rows - r0;
        int tail_cols = cols - c0;
        int tail_count = tail_rows * tail_cols;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        long long scalar_tail = 0;

        for (int r = r0; r < rows; ++r) {
            const int *row = grid + r * stride + c0;
            int i = 0;
            while (tail_cols - i >= (int)vlmax) {
                vint32m1_t v32 = __riscv_vle32_v_i32m1(row + i, vlmax);
                vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vlmax);
                vacc = __riscv_vadd_vv_i64m2(vacc, v64, vlmax);
                i += (int)vlmax;
            }
            for (; i < tail_cols; ++i) {
                scalar_tail += (long long)row[i];
            }
        }

        size_t vl1 = __riscv_vsetvl_e64m1(1);
        vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
        long tmp[1];
        __riscv_vse64_v_i64m1(tmp, vred, vl1);
        long long tail_sum = (long long)tmp[0] + scalar_tail;

        if (tail_count > 0) {
            ret += (long long)d * tail_sum / tail_count;
        }
    }

    return ret;
}
