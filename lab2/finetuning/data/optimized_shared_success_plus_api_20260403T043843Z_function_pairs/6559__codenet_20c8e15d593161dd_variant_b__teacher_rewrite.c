/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6559
 * Dataset record id: teacher::codenet_20c8e15d593161dd_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_20c8e15d593161dd_variant_b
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
void fuse_rowcol_peak_neighborhood(
    int rows,
    int cols,
    const int grid[rows][cols],
    int out[rows][cols],
    int row_max[rows],
    int col_max[cols]
) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        row_max[i] = grid[i][0];
    }
    for (int j = 0; j < cols; ++j) {
        col_max[j] = grid[0][j];
    }

    for (int bi = 0; bi < rows; bi += 4) {
        int i_end = bi + 4;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int rmax = row_max[i];
                for (int j = bj; j < j_end; ++j) {
                    int v = grid[i][j];
                    if (v > rmax) {
                        rmax = v;
                    }
                    if (v > col_max[j]) {
                        col_max[j] = v;
                    }
                }
                row_max[i] = rmax;
            }
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int sum = 0;
            int cnt = 0;

            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if (ni < 0 || ni >= rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if (nj < 0 || nj >= cols) {
                        continue;
                    }
                    sum += grid[ni][nj];
                    cnt += 1;
                }
            }

            int local_avg = sum / cnt;
            int shared_peak = row_max[i] < col_max[j] ? row_max[i] : col_max[j];
            out[i][j] = (grid[i][j] + local_avg + shared_peak) / 3;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fuse_rowcol_peak_neighborhood(int rows,
                                   int cols,
                                   const int grid[rows][cols],
                                   int out[rows][cols],
                                   int row_max[rows],
                                   int col_max[cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    size_t cols_vec = ((size_t)cols / vlmax) * vlmax;

    for (size_t j = 0; j < cols_vec; j += vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&grid[0][j], vlmax);
        __riscv_vse32_v_i32m1((int32_t *)&col_max[j], v, vlmax);
    }
    for (size_t j = cols_vec; j < (size_t)cols; ++j) {
        col_max[j] = grid[0][j];
    }

    const vint32m1_t v_min_init = __riscv_vmv_v_x_i32m1(INT_MIN, vlmax);
    const vint32m1_t v_red_init = __riscv_vmv_v_x_i32m1(INT_MIN, vlmax);

    for (int i = 0; i < rows; ++i) {
        vint32m1_t v_acc = v_min_init;

        for (size_t j = 0; j < cols_vec; j += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&grid[i][j], vlmax);
            v_acc = __riscv_vmax_vv_i32m1(v_acc, v, vlmax);

            vint32m1_t vc = __riscv_vle32_v_i32m1((const int32_t *)&col_max[j], vlmax);
            vc = __riscv_vmax_vv_i32m1(vc, v, vlmax);
            __riscv_vse32_v_i32m1((int32_t *)&col_max[j], vc, vlmax);
        }

        int tail_max = INT_MIN;
        for (size_t j = cols_vec; j < (size_t)cols; ++j) {
            int v = grid[i][j];
            if (v > tail_max) {
                tail_max = v;
            }
            if (v > col_max[j]) {
                col_max[j] = v;
            }
        }

        vint32m1_t v_red = __riscv_vredmax_vs_i32m1_i32m1(v_acc, v_red_init, vlmax);
        int rmax = (int)__riscv_vmv_x_s_i32m1_i32(v_red);
        if (tail_max > rmax) {
            rmax = tail_max;
        }
        row_max[i] = rmax;
    }

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int sum = 0;
                int cnt = 0;
                for (int di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if ((unsigned)ni >= (unsigned)rows) {
                        continue;
                    }
                    for (int dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if ((unsigned)nj >= (unsigned)cols) {
                            continue;
                        }
                        sum += grid[ni][nj];
                        cnt += 1;
                    }
                }
                int local_avg = sum / cnt;
                int shared_peak = row_max[i] < col_max[j] ? row_max[i] : col_max[j];
                out[i][j] = (grid[i][j] + local_avg + shared_peak) / 3;
            }
        }
        return;
    }

    for (int j = 0; j < cols; ++j) {
        int sum = 0;
        int cnt = 0;
        for (int di = -1; di <= 1; ++di) {
            int ni = di;
            if ((unsigned)ni >= (unsigned)rows) {
                continue;
            }
            for (int dj = -1; dj <= 1; ++dj) {
                int nj = j + dj;
                if ((unsigned)nj >= (unsigned)cols) {
                    continue;
                }
                sum += grid[ni][nj];
                cnt += 1;
            }
        }
        int local_avg = sum / cnt;
        int shared_peak = row_max[0] < col_max[j] ? row_max[0] : col_max[j];
        out[0][j] = (grid[0][j] + local_avg + shared_peak) / 3;
    }

    int i_last = rows - 1;
    for (int j = 0; j < cols; ++j) {
        int sum = 0;
        int cnt = 0;
        for (int di = -1; di <= 1; ++di) {
            int ni = i_last + di;
            if ((unsigned)ni >= (unsigned)rows) {
                continue;
            }
            for (int dj = -1; dj <= 1; ++dj) {
                int nj = j + dj;
                if ((unsigned)nj >= (unsigned)cols) {
                    continue;
                }
                sum += grid[ni][nj];
                cnt += 1;
            }
        }
        int local_avg = sum / cnt;
        int shared_peak = row_max[i_last] < col_max[j] ? row_max[i_last] : col_max[j];
        out[i_last][j] = (grid[i_last][j] + local_avg + shared_peak) / 3;
    }

    for (int i = 1; i < rows - 1; ++i) {
        int row_peak = row_max[i];

        {
            int j = 0;
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if ((unsigned)ni >= (unsigned)rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if ((unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    sum += grid[ni][nj];
                    cnt += 1;
                }
            }
            int local_avg = sum / cnt;
            int shared_peak = row_peak < col_max[j] ? row_peak : col_max[j];
            out[i][j] = (grid[i][j] + local_avg + shared_peak) / 3;
        }

        size_t j = 1;
        while (j < (size_t)(cols - 1)) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1) - j);

            const int32_t *r0 = (const int32_t *)&grid[i - 1][j - 1];
            const int32_t *r1 = (const int32_t *)&grid[i][j - 1];
            const int32_t *r2 = (const int32_t *)&grid[i + 1][j - 1];

            vint32m1_t a0 = __riscv_vle32_v_i32m1(r0, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(r0 + 1, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(r0 + 2, vl);
            vint32m1_t s0 = __riscv_vadd_vv_i32m1(a0, a1, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, a2, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(r1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(r1 + 1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(r1 + 2, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(b0, b1, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, b2, vl);

            vint32m1_t c0 = __riscv_vle32_v_i32m1(r2, vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(r2 + 1, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(r2 + 2, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(c0, c1, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, c2, vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, s2, vl);

            vint32m1_t v_avg = __riscv_vdiv_vx_i32m1(v_sum, 9, vl);
            vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)&grid[i][j], vl);
            vint32m1_t v_col = __riscv_vle32_v_i32m1((const int32_t *)&col_max[j], vl);
            vint32m1_t v_peak = __riscv_vmin_vx_i32m1(v_col, row_peak, vl);

            vint32m1_t v_out = __riscv_vadd_vv_i32m1(v_center, v_avg, vl);
            v_out = __riscv_vadd_vv_i32m1(v_out, v_peak, vl);
            v_out = __riscv_vdiv_vx_i32m1(v_out, 3, vl);

            __riscv_vse32_v_i32m1((int32_t *)&out[i][j], v_out, vl);
            j += vl;
        }

        {
            int j = cols - 1;
            int sum = 0;
            int cnt = 0;
            for (int di = -1; di <= 1; ++di) {
                int ni = i + di;
                if ((unsigned)ni >= (unsigned)rows) {
                    continue;
                }
                for (int dj = -1; dj <= 1; ++dj) {
                    int nj = j + dj;
                    if ((unsigned)nj >= (unsigned)cols) {
                        continue;
                    }
                    sum += grid[ni][nj];
                    cnt += 1;
                }
            }
            int local_avg = sum / cnt;
            int shared_peak = row_peak < col_max[j] ? row_peak : col_max[j];
            out[i][j] = (grid[i][j] + local_avg + shared_peak) / 3;
        }
    }
}
