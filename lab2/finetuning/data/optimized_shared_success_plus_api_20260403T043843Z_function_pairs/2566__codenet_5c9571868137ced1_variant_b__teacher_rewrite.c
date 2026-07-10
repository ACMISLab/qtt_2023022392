/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2566
 * Dataset record id: teacher::codenet_5c9571868137ced1_variant_b::grounded_direct_v1
 * sample_id: codenet_5c9571868137ced1_variant_b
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
unsigned compact_matrix_row_and_block_sum(int *matrix, unsigned rows, unsigned cols, unsigned remove_row, int *block_sum)
{
    if (matrix == 0 || rows == 0 || cols == 0 || remove_row >= rows) {
        return rows;
    }

    for (unsigned r = remove_row; r + 1 < rows; ++r) {
        int *dst = matrix + r * cols;
        int *src = matrix + (r + 1) * cols;
        for (unsigned c = 0; c < cols; ++c) {
            dst[c] = src[c];
        }
    }

    rows--;

    if (block_sum == 0 || rows < 2 || cols < 2) {
        return rows;
    }

    for (unsigned r = 0; r + 1 < rows; ++r) {
        for (unsigned c = 0; c + 1 < cols; ++c) {
            unsigned p = r * cols + c;
            block_sum[r * (cols - 1) + c] =
                matrix[p] + matrix[p + 1] + matrix[p + cols] + matrix[p + cols + 1];
        }
    }

    return rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned compact_matrix_row_and_block_sum(int *matrix, unsigned rows, unsigned cols, unsigned remove_row, int *block_sum)
{
    if (matrix == 0 || rows == 0 || cols == 0 || remove_row >= rows) {
        return rows;
    }

    for (unsigned r = remove_row; r + 1 < rows; ++r) {
        int *dst = matrix + r * cols;
        const int *src = matrix + (r + 1) * cols;
        unsigned c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + c), v, vl);
            c += (unsigned)vl;
        }
    }

    rows--;

    if (block_sum == 0 || rows < 2 || cols < 2) {
        return rows;
    }

    unsigned out_cols = cols - 1;
    for (unsigned r = 0; r + 1 < rows; ++r) {
        const int *row0 = matrix + r * cols;
        const int *row1 = matrix + (r + 1) * cols;
        int *out = block_sum + r * out_cols;
        unsigned c = 0;
        while (c < out_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_cols - c));
            vint32m1_t a = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t b = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);
            vint32m1_t d = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t e = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);
            vint32m1_t s0 = __riscv_vadd_vv_i32m1(a, b, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(d, e, vl);
            vint32m1_t s = __riscv_vadd_vv_i32m1(s0, s1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + c), s, vl);
            c += (unsigned)vl;
        }
    }

    return rows;
}
