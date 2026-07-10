/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2413
 * Dataset record id: teacher::codenet_578411f453f6f622_variant_b::grounded_direct_v1
 * sample_id: codenet_578411f453f6f622_variant_b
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
void anti_diagonal_window_accumulate(const int *input, int rows, int cols, int window, int *output) {
    if (!input || !output || rows <= 0 || cols <= 0 || window <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int ni = rows - 1 - i;
        int *out_row = output + i * cols;

        for (int col = 0; col < cols; ++col) {
            int sum = 0;

            for (int j = 0; j < window; ++j) {
                int ij = ni - j;

                for (int k = 0; k < window; ++k) {
                    int ijk = ij - k;
                    int cc = col + j - k;

                    if (ijk >= 0 && ijk < rows && cc >= 0 && cc < cols) {
                        const int *in_row = input + ijk * cols;
                        sum += in_row[cc];
                    }
                }
            }

            out_row[col] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void anti_diagonal_window_accumulate(const int *input, int rows, int cols, int window, int *output)
{
    if (!input || !output || rows <= 0 || cols <= 0 || window <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int ni = rows - 1 - i;
        int *out_row = output + i * cols;

        int interior_start = window - 1;
        int interior_end = cols - window;

        int left_end = interior_start;
        if (left_end < 0) left_end = 0;
        if (left_end > cols) left_end = cols;

        for (int col = 0; col < left_end; ++col) {
            int sum = 0;
            for (int j = 0; j < window; ++j) {
                int ij = ni - j;
                for (int k = 0; k < window; ++k) {
                    int ijk = ij - k;
                    int cc = col + j - k;
                    if (ijk >= 0 && ijk < rows && cc >= 0 && cc < cols) {
                        const int *in_row = input + ijk * cols;
                        sum += in_row[cc];
                    }
                }
            }
            out_row[col] = sum;
        }

        if (interior_start < 0) interior_start = 0;
        if (interior_end > cols - 1) interior_end = cols - 1;

        if (interior_start <= interior_end) {
            int col = interior_start;
            while (col <= interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - col + 1));
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

                for (int j = 0; j < window; ++j) {
                    int ij = ni - j;
                    for (int k = 0; k < window; ++k) {
                        int ijk = ij - k;
                        if (ijk >= 0 && ijk < rows) {
                            int delta = j - k;
                            const int *in_row = input + ijk * cols;
                            const int *src = in_row + col + delta;
                            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)src, vl);
                            acc = __riscv_vadd_vv_i32m1(acc, v, vl);
                        }
                    }
                }

                __riscv_vse32_v_i32m1((int32_t *)(out_row + col), acc, vl);
                col += (int)vl;
            }
        }

        int right_start = interior_end + 1;
        if (right_start < left_end) right_start = left_end;
        if (right_start < 0) right_start = 0;
        if (right_start > cols) right_start = cols;

        for (int col = right_start; col < cols; ++col) {
            int sum = 0;
            for (int j = 0; j < window; ++j) {
                int ij = ni - j;
                for (int k = 0; k < window; ++k) {
                    int ijk = ij - k;
                    int cc = col + j - k;
                    if (ijk >= 0 && ijk < rows && cc >= 0 && cc < cols) {
                        const int *in_row = input + ijk * cols;
                        sum += in_row[cc];
                    }
                }
            }
            out_row[col] = sum;
        }
    }
}
