/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5370
 * Dataset record id: teacher::codenet_d5a623cda2b2cf2b_variant_b::grounded_direct_v1
 * sample_id: codenet_d5a623cda2b2cf2b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
void insert_column_with_neighborhood_bias(
    int *matrix,
    int rows,
    int cols_capacity,
    int *cols_used,
    int index,
    int to_left,
    const int *column_data
) {
    if (!matrix || !cols_used || rows <= 0 || cols_capacity <= 0) {
        return;
    }

    int used = *cols_used;
    if (used < 0 || used >= cols_capacity) {
        return;
    }

    if (used == 0) {
        for (int r = 0; r < rows; ++r) {
            matrix[r * cols_capacity] = column_data ? column_data[r] : 0;
        }
        *cols_used = 1;
        return;
    }

    if (index < 0 || index >= used) {
        return;
    }

    int start_col = to_left ? index : index + 1;
    if (start_col < 0) {
        start_col = 0;
    }
    if (start_col > used) {
        start_col = used;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = used - 1; c >= start_col; --c) {
            matrix[r * cols_capacity + c + 1] = matrix[r * cols_capacity + c];
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_begin = (r > 0) ? (r - 1) : r;
        int row_end = (r + 1 < rows) ? (r + 1) : r;
        int col_begin = (start_col > 0) ? (start_col - 1) : 0;
        int col_end = (start_col < used) ? (start_col + 1) : (used - 1);

        int sum = 0;
        int count = 0;
        for (int rr = row_begin; rr <= row_end; ++rr) {
            for (int cc = col_begin; cc <= col_end; ++cc) {
                if (rr == r && cc == start_col) {
                    continue;
                }
                sum += matrix[rr * cols_capacity + cc];
                ++count;
            }
        }

        int base = column_data ? column_data[r] : 0;
        matrix[r * cols_capacity + start_col] = base + (count > 0 ? (sum / count) : 0);
    }

    *cols_used = used + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insert_column_with_neighborhood_bias(int *matrix, int rows, int cols_capacity, int *cols_used, int index, int to_left, const int *column_data)
{
    if (!matrix || !cols_used || rows <= 0 || cols_capacity <= 0) {
        return;
    }

    int used = *cols_used;
    if (used < 0 || used >= cols_capacity) {
        return;
    }

    if (used == 0) {
        for (int r = 0; r < rows; ++r) {
            matrix[r * cols_capacity] = column_data ? column_data[r] : 0;
        }
        *cols_used = 1;
        return;
    }

    if (index < 0 || index >= used) {
        return;
    }

    int start_col = to_left ? index : index + 1;
    if (start_col < 0) {
        start_col = 0;
    }
    if (start_col > used) {
        start_col = used;
    }

    int shift_len = used - start_col;
    if (shift_len > 0) {
        for (int r = 0; r < rows; ++r) {
            int *row = matrix + r * cols_capacity;
            int c = used - 1;

            while (c >= start_col) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(c - start_col + 1));
                int chunk_start = c - (int)vl + 1;
                vint32m1_t v = __riscv_vle32_v_i32m1(row + chunk_start, vl);
                __riscv_vse32_v_i32m1(row + chunk_start + 1, v, vl);
                c -= (int)vl;
            }
        }
    }

    int col_begin = (start_col > 0) ? (start_col - 1) : 0;
    int col_end = (start_col < used) ? (start_col + 1) : (used - 1);

    for (int r = 0; r < rows; ++r) {
        int row_begin = (r > 0) ? (r - 1) : r;
        int row_end = (r + 1 < rows) ? (r + 1) : r;

        int sum = 0;
        int count = 0;
        for (int rr = row_begin; rr <= row_end; ++rr) {
            for (int cc = col_begin; cc <= col_end; ++cc) {
                if (rr == r && cc == start_col) {
                    continue;
                }
                sum += matrix[rr * cols_capacity + cc];
                ++count;
            }
        }

        int base = column_data ? column_data[r] : 0;
        matrix[r * cols_capacity + start_col] = base + (count > 0 ? (sum / count) : 0);
    }

    *cols_used = used + 1;
}
