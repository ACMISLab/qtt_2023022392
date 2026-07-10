/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1456
 * Dataset record id: teacher::codenet_34bf320acd89e860_variant_b::grounded_direct_v1
 * sample_id: codenet_34bf320acd89e860_variant_b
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
int has_ordered_submatrix(const int *matrix, int rows, int cols, int block_rows, int block_cols) {
    int top, left, r, c;
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) return 0;
    if (block_rows > rows || block_cols > cols) return 0;

    for (top = 0; top <= rows - block_rows; ++top) {
        for (left = 0; left <= cols - block_cols; ++left) {
            int ok = 1;
            int prev_row_sum = 0;
            int has_prev = 0;

            for (r = 0; r < block_rows; ++r) {
                int base = (top + r) * cols + left;
                int row_sum = matrix[base];

                for (c = 1; c < block_cols; ++c) {
                    int a = matrix[base + c - 1];
                    int b = matrix[base + c];
                    row_sum += b;
                    if (a > b) {
                        ok = 0;
                        break;
                    }
                }

                if (!ok) break;
                if (has_prev && prev_row_sum > row_sum) {
                    ok = 0;
                    break;
                }

                prev_row_sum = row_sum;
                has_prev = 1;
            }

            if (ok) return 1;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_ordered_submatrix(const int *matrix, int rows, int cols, int block_rows, int block_cols)
{
    int top, left, r, c;
    if (!matrix || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) return 0;
    if (block_rows > rows || block_cols > cols) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (top = 0; top <= rows - block_rows; ++top) {
        for (left = 0; left <= cols - block_cols; ++left) {
            int ok = 1;
            int prev_row_sum = 0;
            int has_prev = 0;

            for (r = 0; r < block_rows; ++r) {
                int base = (top + r) * cols + left;

                for (c = 1; c < block_cols; ++c) {
                    int a = matrix[base + c - 1];
                    int b = matrix[base + c];
                    if (a > b) {
                        ok = 0;
                        break;
                    }
                }
                if (!ok) break;

                const int32_t *row_ptr = (const int32_t *)(matrix + base);
                vint32m1_t vacc = vzero;
                int remaining = block_cols;
                int offset = 0;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + offset, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);

                    offset += (int)vl;
                    remaining -= (int)vl;
                }

                vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t tmp[1];
                __riscv_vse32_v_i32m1(tmp, red, 1);
                int row_sum = (int)tmp[0];

                if (has_prev && prev_row_sum > row_sum) {
                    ok = 0;
                    break;
                }

                prev_row_sum = row_sum;
                has_prev = 1;
            }

            if (ok) return 1;
        }
    }

    return 0;
}
