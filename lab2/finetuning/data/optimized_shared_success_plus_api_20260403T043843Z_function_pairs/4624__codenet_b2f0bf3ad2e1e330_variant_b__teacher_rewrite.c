/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4624
 * Dataset record id: teacher::codenet_b2f0bf3ad2e1e330_variant_b::grounded_direct_v1
 * sample_id: codenet_b2f0bf3ad2e1e330_variant_b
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
int block_selection_sort_and_accumulate(int *matrix, int rows, int cols, int stride, int block_cols)
{
    int r, c, i, j;
    int score = 0;

    if (!matrix || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (block_cols < 2) {
        block_cols = 2;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * stride;
        for (c = 0; c < cols; c += block_cols) {
            int end = c + block_cols;
            if (end > cols) {
                end = cols;
            }

            for (i = c; i < end - 1; ++i) {
                int min_idx = i;
                for (j = i + 1; j < end; ++j) {
                    if (matrix[row_base + j] < matrix[row_base + min_idx]) {
                        min_idx = j;
                    }
                }
                if (min_idx != i) {
                    int tmp = matrix[row_base + i];
                    matrix[row_base + i] = matrix[row_base + min_idx];
                    matrix[row_base + min_idx] = tmp;
                }
            }

            score += matrix[row_base + c];
        }
    }

    for (r = 0; r + 1 < rows; r += 2) {
        int row0 = r * stride;
        int row1 = (r + 1) * stride;
        for (c = 0; c + 1 < cols; c += 2) {
            int sum2x2 = matrix[row0 + c] + matrix[row0 + c + 1]
                       + matrix[row1 + c] + matrix[row1 + c + 1];
            matrix[row0 + c] = sum2x2;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_selection_sort_and_accumulate(int *matrix, int rows, int cols, int stride, int block_cols)
{
    int r, c, i, j;
    int score = 0;

    if (!matrix || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }
    if (block_cols < 2) {
        block_cols = 2;
    }

    for (r = 0; r < rows; ++r) {
        int row_base = r * stride;
        for (c = 0; c < cols; c += block_cols) {
            int end = c + block_cols;
            if (end > cols) {
                end = cols;
            }

            for (i = c; i < end - 1; ++i) {
                int min_idx = i;
                for (j = i + 1; j < end; ++j) {
                    if (matrix[row_base + j] < matrix[row_base + min_idx]) {
                        min_idx = j;
                    }
                }
                if (min_idx != i) {
                    int tmp = matrix[row_base + i];
                    matrix[row_base + i] = matrix[row_base + min_idx];
                    matrix[row_base + min_idx] = tmp;
                }
            }

            score += matrix[row_base + c];
        }
    }

    {
        ptrdiff_t pair_byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));
        for (r = 0; r + 1 < rows; r += 2) {
            int row0 = r * stride;
            int row1 = (r + 1) * stride;
            int pair_count = cols / 2;
            int p = 0;

            while (p < pair_count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - p));

                int *row0_base = matrix + row0 + (p << 1);
                int *row1_base = matrix + row1 + (p << 1);

                vint32m1x2_t seg0 = __riscv_vlseg2e32_v_i32m1x2((const int32_t *)row0_base, vl);
                vint32m1x2_t seg1 = __riscv_vlseg2e32_v_i32m1x2((const int32_t *)row1_base, vl);

                vint32m1_t sum01 = __riscv_vadd_vv_i32m1(seg0.__val[0], seg0.__val[1], vl);
                vint32m1_t sum23 = __riscv_vadd_vv_i32m1(seg1.__val[0], seg1.__val[1], vl);
                vint32m1_t sum2x2 = __riscv_vadd_vv_i32m1(sum01, sum23, vl);

                __riscv_vsse32_v_i32m1((int32_t *)row0_base, pair_byte_stride, sum2x2, vl);
                p += (int)vl;
            }
        }
    }

    return score;
}
