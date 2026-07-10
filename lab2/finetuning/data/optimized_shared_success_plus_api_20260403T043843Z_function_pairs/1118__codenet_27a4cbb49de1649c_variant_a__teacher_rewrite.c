/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1118
 * Dataset record id: teacher::codenet_27a4cbb49de1649c_variant_a::grounded_direct_v1
 * sample_id: codenet_27a4cbb49de1649c_variant_a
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
int collect_grid_conflicts(const char *grid,
                           int rows,
                           int cols,
                           int row_stride,
                           int box_h,
                           int box_w,
                           unsigned short *row_mask,
                           unsigned short *col_mask,
                           unsigned short *box_mask,
                           int *cell_conflict) {
    int i, j;
    int box_rows, box_cols, box_count;
    int total_conflicts = 0;

    if (rows <= 0 || cols <= 0 || row_stride < cols || box_h <= 0 || box_w <= 0) {
        return -1;
    }

    box_rows = (rows + box_h - 1) / box_h;
    box_cols = (cols + box_w - 1) / box_w;
    box_count = box_rows * box_cols;

    for (i = 0; i < rows; ++i) {
        row_mask[i] = 0;
    }
    for (j = 0; j < cols; ++j) {
        col_mask[j] = 0;
    }
    for (i = 0; i < box_count; ++i) {
        box_mask[i] = 0;
    }
    for (i = 0; i < rows * cols; ++i) {
        cell_conflict[i] = 0;
    }

    for (i = 0; i < rows; ++i) {
        const char *row_ptr = grid + i * row_stride;
        for (j = 0; j < cols; ++j) {
            char c = row_ptr[j];
            int idx = i * cols + j;
            int box_id, conflicts, value;
            unsigned short bit;

            if (c == '.' || c == '0') {
                continue;
            }
            if (c < '1' || c > '9') {
                cell_conflict[idx] = -1;
                continue;
            }

            value = c - '0';
            bit = (unsigned short)(1u << value);
            box_id = (i / box_h) * box_cols + (j / box_w);
            conflicts = 0;

            if ((row_mask[i] & bit) != 0) {
                ++conflicts;
            }
            if ((col_mask[j] & bit) != 0) {
                ++conflicts;
            }
            if ((box_mask[box_id] & bit) != 0) {
                ++conflicts;
            }

            row_mask[i] = (unsigned short)(row_mask[i] | bit);
            col_mask[j] = (unsigned short)(col_mask[j] | bit);
            box_mask[box_id] = (unsigned short)(box_mask[box_id] | bit);

            cell_conflict[idx] = conflicts;
            total_conflicts += conflicts;
        }
    }

    return total_conflicts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_grid_conflicts(const char *grid,
                           int rows,
                           int cols,
                           int row_stride,
                           int box_h,
                           int box_w,
                           unsigned short *row_mask,
                           unsigned short *col_mask,
                           unsigned short *box_mask,
                           int *cell_conflict)
{
    int i, j;
    int box_rows, box_cols, box_count;
    int total_conflicts = 0;

    if (rows <= 0 || cols <= 0 || row_stride < cols || box_h <= 0 || box_w <= 0) {
        return -1;
    }

    box_rows = (rows + box_h - 1) / box_h;
    box_cols = (cols + box_w - 1) / box_w;
    box_count = box_rows * box_cols;

    for (i = 0; i < rows; ++i) {
        row_mask[i] = 0;
    }
    for (j = 0; j < cols; ++j) {
        col_mask[j] = 0;
    }
    for (i = 0; i < box_count; ++i) {
        box_mask[i] = 0;
    }

    size_t total_cells = (size_t)rows * (size_t)cols;
    size_t idx0 = 0;
    while (idx0 < total_cells) {
        size_t vl = __riscv_vsetvl_e32m1(total_cells - idx0);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(cell_conflict + idx0), vzero, vl);
        idx0 += vl;
    }

    for (i = 0; i < rows; ++i) {
        const char *row_ptr = grid + (size_t)i * (size_t)row_stride;
        int box_row_base = (i / box_h) * box_cols;

        for (j = 0; j < cols; ++j) {
            char c = row_ptr[j];
            int idx = i * cols + j;

            if (c == '.' || c == '0') {
                continue;
            }
            if (c < '1' || c > '9') {
                cell_conflict[idx] = -1;
                continue;
            }

            int value = c - '0';
            unsigned short bit = (unsigned short)(1u << value);
            int box_id = box_row_base + (j / box_w);

            int conflicts = 0;
            if ((row_mask[i] & bit) != 0) {
                ++conflicts;
            }
            if ((col_mask[j] & bit) != 0) {
                ++conflicts;
            }
            if ((box_mask[box_id] & bit) != 0) {
                ++conflicts;
            }

            row_mask[i] = (unsigned short)(row_mask[i] | bit);
            col_mask[j] = (unsigned short)(col_mask[j] | bit);
            box_mask[box_id] = (unsigned short)(box_mask[box_id] | bit);

            cell_conflict[idx] = conflicts;
            total_conflicts += conflicts;
        }
    }

    return total_conflicts;
}
