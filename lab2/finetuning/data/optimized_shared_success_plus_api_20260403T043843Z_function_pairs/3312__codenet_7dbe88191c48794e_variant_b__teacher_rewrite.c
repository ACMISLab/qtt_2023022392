/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3312
 * Dataset record id: teacher::codenet_7dbe88191c48794e_variant_b::grounded_direct_v1
 * sample_id: codenet_7dbe88191c48794e_variant_b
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
int rebalance_matrix_columns(int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols)
        return 0;

    int swaps = 0;
    int band = 0;
    while (band < rows - 1) {
        int col = 1;
        while (col < cols) {
            int lt = band * stride + (col - 1);
            int rt = band * stride + col;
            int lb = (band + 1) * stride + (col - 1);
            int rb = (band + 1) * stride + col;

            int left_score = matrix[lt] + matrix[lb];
            int right_score = matrix[rt] + matrix[rb];

            if (right_score >= left_score) {
                col++;
            } else {
                int tmp = matrix[lt];
                matrix[lt] = matrix[rt];
                matrix[rt] = tmp;

                tmp = matrix[lb];
                matrix[lb] = matrix[rb];
                matrix[rb] = tmp;

                swaps++;
                if (col > 1)
                    col--;
                else
                    col = 1;
            }
        }
        band++;
    }

    return swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_matrix_columns(int *matrix, int rows, int cols, int stride)
{
    if (matrix == 0 || rows < 2 || cols < 2 || stride < cols)
        return 0;

    int swaps = 0;
    ptrdiff_t row_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vl2 = __riscv_vsetvl_e32m1((size_t)2);

    int band = 0;
    while (band < rows - 1) {
        int top_base = band * stride;
        int col = 1;

        while (col < cols) {
            int left_top = top_base + (col - 1);
            int right_top = top_base + col;

            if (vl2 == 2) {
                vint32m1_t vleft = __riscv_vlse32_v_i32m1(matrix + left_top, row_byte_stride, vl2);
                vint32m1_t vright = __riscv_vlse32_v_i32m1(matrix + right_top, row_byte_stride, vl2);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl2);
                vint32m1_t vlsum = __riscv_vredsum_vs_i32m1_i32m1(vleft, vzero, vl2);
                vint32m1_t vrsum = __riscv_vredsum_vs_i32m1_i32m1(vright, vzero, vl2);
                int left_score = __riscv_vmv_x_s_i32m1_i32(vlsum);
                int right_score = __riscv_vmv_x_s_i32m1_i32(vrsum);

                if (right_score >= left_score) {
                    col++;
                } else {
                    __riscv_vsse32_v_i32m1(matrix + left_top, row_byte_stride, vright, vl2);
                    __riscv_vsse32_v_i32m1(matrix + right_top, row_byte_stride, vleft, vl2);

                    swaps++;
                    if (col > 1)
                        col--;
                    else
                        col = 1;
                }
            } else {
                int lt = top_base + (col - 1);
                int rt = top_base + col;
                int lb = (band + 1) * stride + (col - 1);
                int rb = (band + 1) * stride + col;

                int left_score = matrix[lt] + matrix[lb];
                int right_score = matrix[rt] + matrix[rb];

                if (right_score >= left_score) {
                    col++;
                } else {
                    int tmp = matrix[lt];
                    matrix[lt] = matrix[rt];
                    matrix[rt] = tmp;

                    tmp = matrix[lb];
                    matrix[lb] = matrix[rb];
                    matrix[rb] = tmp;

                    swaps++;
                    if (col > 1)
                        col--;
                    else
                        col = 1;
                }
            }
        }
        band++;
    }

    return swaps;
}
