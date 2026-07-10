/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6752
 * Dataset record id: teacher::codenet_3c72213e32a66c2b_variant_b::grounded_direct_v1
 * sample_id: codenet_3c72213e32a66c2b_variant_b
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
int optimize_staircase_blocks(const int *matrix, int rows, int cols, int row, int last_col, int *used_cols, int *path_cols, int *best_path_cols, int *best_score, int score_so_far)
{
    if (row >= rows) {
        if (score_so_far > *best_score) {
            *best_score = score_so_far;
            for (int i = 0; i < rows; ++i) {
                best_path_cols[i] = path_cols[i];
            }
        }
        return 0;
    }

    int moved = 0;
    for (int c = last_col + 1; c < cols; ++c) {
        if (used_cols[c]) {
            continue;
        }

        int block_sum = 0;
        for (int rr = row - 1; rr <= row + 1; ++rr) {
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int cc = c - 1; cc <= c + 1; ++cc) {
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                block_sum += matrix[rr * cols + cc];
            }
        }

        used_cols[c] = 1;
        path_cols[row] = c;
        optimize_staircase_blocks(
            matrix, rows, cols, row + 1, c,
            used_cols, path_cols, best_path_cols, best_score,
            score_so_far + block_sum
        );
        used_cols[c] = 0;
        moved = 1;
    }

    if (!moved && score_so_far > *best_score) {
        *best_score = score_so_far;
        for (int i = 0; i < rows; ++i) {
            best_path_cols[i] = (i < row) ? path_cols[i] : -1;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int optimize_staircase_blocks(const int *matrix, int rows, int cols, int row, int last_col, int *used_cols, int *path_cols, int *best_path_cols, int *best_score, int score_so_far)
{
    if (row >= rows) {
        if (score_so_far > *best_score) {
            *best_score = score_so_far;
            int i = 0;
            while (i < rows) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(path_cols + i), vl);
                __riscv_vse32_v_i32m1((int32_t *)(best_path_cols + i), v, vl);
                i += (int)vl;
            }
        }
        return 0;
    }

    int moved = 0;
    for (int c = last_col + 1; c < cols; ++c) {
        if (used_cols[c]) {
            continue;
        }

        int block_sum = 0;
        for (int rr = row - 1; rr <= row + 1; ++rr) {
            if (rr < 0 || rr >= rows) {
                continue;
            }

            int cc_start = c - 1;
            if (cc_start < 0) {
                cc_start = 0;
            }
            int cc_end = c + 1;
            if (cc_end >= cols) {
                cc_end = cols - 1;
            }

            const int *base = matrix + rr * cols;
            for (int cc = cc_start; cc <= cc_end; ++cc) {
                block_sum += base[cc];
            }
        }

        used_cols[c] = 1;
        path_cols[row] = c;
        optimize_staircase_blocks(
            matrix, rows, cols, row + 1, c,
            used_cols, path_cols, best_path_cols, best_score,
            score_so_far + block_sum
        );
        used_cols[c] = 0;
        moved = 1;
    }

    if (!moved && score_so_far > *best_score) {
        *best_score = score_so_far;

        int i = 0;
        int prefix = row < rows ? row : rows;
        while (i < prefix) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(prefix - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(path_cols + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(best_path_cols + i), v, vl);
            i += (int)vl;
        }

        while (i < rows) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - i));
            vint32m1_t neg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(best_path_cols + i), neg1, vl);
            i += (int)vl;
        }
    }

    return 0;
}
