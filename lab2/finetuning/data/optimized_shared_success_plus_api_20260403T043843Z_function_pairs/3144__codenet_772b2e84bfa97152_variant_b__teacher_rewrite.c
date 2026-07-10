/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3144
 * Dataset record id: teacher::codenet_772b2e84bfa97152_variant_b::grounded_direct_v1
 * sample_id: codenet_772b2e84bfa97152_variant_b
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
int trace_rising_band(const int *mat, int rows, int cols, int row, int col, int *choice_cols, int *band_score) {
    if (!mat || !choice_cols || !band_score || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
        return 0;
    }

    int old_col = choice_cols[row];
    choice_cols[row] = col;

    if (row > 0) {
        int prev_col = choice_cols[row - 1];
        if (prev_col < 0 || prev_col >= cols) {
            choice_cols[row] = old_col;
            return 0;
        }
        int prev_val = mat[(row - 1) * cols + prev_col];
        int cur_val = mat[row * cols + col];
        if (cur_val <= prev_val) {
            choice_cols[row] = old_col;
            return 0;
        }
    }

    if (row == rows - 1) {
        int total = 0;
        for (int r = 0; r < rows; ++r) {
            int c = choice_cols[r];
            int local_sum = 0;
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc >= 0 && nc < cols) {
                    local_sum += mat[r * cols + nc];
                }
            }
            total += local_sum;
        }
        *band_score = total;
        return 1;
    }

    for (int step = 0; step < 2; ++step) {
        int next_col = col + step;
        if (next_col < cols) {
            if (trace_rising_band(mat, rows, cols, row + 1, next_col, choice_cols, band_score)) {
                return 1;
            }
        }
    }

    choice_cols[row] = old_col;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trace_rising_band(const int *mat, int rows, int cols, int row, int col, int *choice_cols, int *band_score)
{
    if (!mat || !choice_cols || !band_score || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
        return 0;
    }

    int old_col = choice_cols[row];
    choice_cols[row] = col;

    if (row > 0) {
        int prev_col = choice_cols[row - 1];
        if (prev_col < 0 || prev_col >= cols) {
            choice_cols[row] = old_col;
            return 0;
        }
        int prev_val = mat[(row - 1) * cols + prev_col];
        int cur_val = mat[row * cols + col];
        if (cur_val <= prev_val) {
            choice_cols[row] = old_col;
            return 0;
        }
    }

    if (row == rows - 1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int r = 0; r < rows; ++r) {
            int c = choice_cols[r];
            int start = c - 1;
            int end = c + 1;
            if (start < 0) {
                start = 0;
            }
            if (end > cols - 1) {
                end = cols - 1;
            }
            if (start <= end) {
                int len = end - start + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)len);
                vint32m1_t v = __riscv_vle32_v_i32m1(mat + r * cols + start, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            }
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int total = 0;
        __riscv_vse32_v_i32m1(&total, red, 1);
        *band_score = total;
        return 1;
    }

    for (int step = 0; step < 2; ++step) {
        int next_col = col + step;
        if (next_col < cols) {
            if (trace_rising_band(mat, rows, cols, row + 1, next_col, choice_cols, band_score)) {
                return 1;
            }
        }
    }

    choice_cols[row] = old_col;
    return 0;
}
