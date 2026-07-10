/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4973
 * Dataset record id: teacher::codenet_c2c599c9385e7848_variant_b::grounded_direct_v1
 * sample_id: codenet_c2c599c9385e7848_variant_b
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
int filter_matrix_with_pivot_neighborhood(const int *matrix, int rows, int cols, int pivot,
                                          int *packed_sums, int packed_capacity,
                                          int *row_selected_count, int *row_longest_run)
{
    int i, j, di, dj;
    int total_written = 0;

    if (matrix == 0 || packed_sums == 0 || row_selected_count == 0 || row_longest_run == 0) {
        return 0;
    }

    if (rows <= 0 || cols <= 0 || packed_capacity <= 0) {
        for (i = 0; i < rows; ++i) {
            row_selected_count[i] = 0;
            row_longest_run[i] = 0;
        }
        return 0;
    }

    for (i = 0; i < rows; ++i) {
        int selected = 0;
        int current_run = 0;
        int best_run = 0;

        for (j = 0; j < cols; ++j) {
            int center = matrix[i * cols + j];

            if (center >= pivot) {
                int sum = 0;
                current_run++;
                if (current_run > best_run) {
                    best_run = current_run;
                }

                for (di = -1; di <= 1; ++di) {
                    int ni = i + di;
                    if (ni < 0 || ni >= rows) {
                        continue;
                    }
                    for (dj = -1; dj <= 1; ++dj) {
                        int nj = j + dj;
                        if (nj < 0 || nj >= cols) {
                            continue;
                        }
                        sum += matrix[ni * cols + nj];
                    }
                }

                if (total_written < packed_capacity) {
                    packed_sums[total_written] = sum;
                    total_written++;
                }
                selected++;
            } else {
                current_run = 0;
            }
        }

        row_selected_count[i] = selected;
        row_longest_run[i] = best_run;
    }

    return total_written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_matrix_with_pivot_neighborhood(const int *matrix, int rows, int cols, int pivot, int *packed_sums, int packed_capacity, int *row_selected_count, int *row_longest_run)
{
    int i, j, di, dj;
    int total_written = 0;

    if (matrix == 0 || packed_sums == 0 || row_selected_count == 0 || row_longest_run == 0) {
        return 0;
    }

    if (rows <= 0 || cols <= 0 || packed_capacity <= 0) {
        for (i = 0; i < rows; ++i) {
            row_selected_count[i] = 0;
            row_longest_run[i] = 0;
        }
        return 0;
    }

    for (i = 0; i < rows; ++i) {
        int selected = 0;
        int current_run = 0;
        int best_run = 0;

        int row_has_vectorized_interior = (i > 0 && i < rows - 1 && cols > 2);
        int row_neighbors[cols];
        const int *row_curr = matrix + i * cols;

        if (row_has_vectorized_interior) {
            const int *row_above = row_curr - cols;
            const int *row_below = row_curr + cols;
            int interior = cols - 2;
            int off = 0;

            while (off < interior) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior - off));
                int j0 = 1 + off;

                vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_above + j0 - 1), vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_above + j0), vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_above + j0 + 1), vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + j0 - 1), vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + j0), vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + j0 + 1), vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(row_below + j0 - 1), vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(row_below + j0), vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(row_below + j0 + 1), vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vl);
                s = __riscv_vadd_vv_i32m1(s, a2, vl);
                s = __riscv_vadd_vv_i32m1(s, b0, vl);
                s = __riscv_vadd_vv_i32m1(s, b1, vl);
                s = __riscv_vadd_vv_i32m1(s, b2, vl);
                s = __riscv_vadd_vv_i32m1(s, c0, vl);
                s = __riscv_vadd_vv_i32m1(s, c1, vl);
                s = __riscv_vadd_vv_i32m1(s, c2, vl);

                __riscv_vse32_v_i32m1((int32_t *)(row_neighbors + j0), s, vl);
                off += (int)vl;
            }
        }

        for (j = 0; j < cols; ++j) {
            int center = row_curr[j];

            if (center >= pivot) {
                int sum = 0;
                current_run++;
                if (current_run > best_run) {
                    best_run = current_run;
                }

                if (row_has_vectorized_interior && j > 0 && j < cols - 1) {
                    sum = row_neighbors[j];
                } else {
                    for (di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if (ni < 0 || ni >= rows) {
                            continue;
                        }
                        const int *row_n = matrix + ni * cols;
                        for (dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if (nj < 0 || nj >= cols) {
                                continue;
                            }
                            sum += row_n[nj];
                        }
                    }
                }

                if (total_written < packed_capacity) {
                    packed_sums[total_written] = sum;
                    total_written++;
                }
                selected++;
            } else {
                current_run = 0;
            }
        }

        row_selected_count[i] = selected;
        row_longest_run[i] = best_run;
    }

    return total_written;
}
