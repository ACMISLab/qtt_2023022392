/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1087
 * Dataset record id: teacher::codenet_26795650bb258ddc_variant_b::grounded_direct_v1
 * sample_id: codenet_26795650bb258ddc_variant_b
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
int neighborhood_sum_until_empty_row(const int *matrix, int rows, int cols, int *out) {
    int r, c;
    int processed = 0;

    if (!matrix || !out || rows < 3 || cols < 3) {
        return -1;
    }

    for (r = 1; r < rows - 1; r++) {
        int row_nonzero = 0;
        for (c = 1; c < cols - 1; c++) {
            int idx = r * cols + c;
            out[idx] =
                matrix[idx - cols - 1] + matrix[idx - cols] + matrix[idx - cols + 1] +
                matrix[idx - 1] + matrix[idx] + matrix[idx + 1] +
                matrix[idx + cols - 1] + matrix[idx + cols] + matrix[idx + cols + 1];
            if (matrix[idx] != 0) {
                row_nonzero = 1;
            }
        }
        if (!row_nonzero) {
            break;
        }
        processed++;
    }

    for (c = 0; c < cols; c++) {
        out[c] = 0;
        out[(rows - 1) * cols + c] = 0;
    }
    for (r = 1; r < rows - 1; r++) {
        out[r * cols] = 0;
        out[r * cols + (cols - 1)] = 0;
    }

    return processed - 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_sum_until_empty_row(const int *matrix, int rows, int cols, int *out) {
    int r, c;
    int processed = 0;

    if (!matrix || !out || rows < 3 || cols < 3) {
        return -1;
    }

    for (r = 1; r < rows - 1; ++r) {
        int row_nonzero = 0;
        int c_inner = 1;
        int row_base = r * cols;

        while (c_inner < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c_inner));
            int idx = row_base + c_inner;

            vint32m1_t top_l = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx - cols - 1), vl);
            vint32m1_t top_m = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx - cols), vl);
            vint32m1_t top_r = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx - cols + 1), vl);
            vint32m1_t mid_l = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx - 1), vl);
            vint32m1_t mid_m = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx), vl);
            vint32m1_t mid_r = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx + 1), vl);
            vint32m1_t bot_l = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx + cols - 1), vl);
            vint32m1_t bot_m = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx + cols), vl);
            vint32m1_t bot_r = __riscv_vle32_v_i32m1((const int32_t *)(matrix + idx + cols + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(top_l, top_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, top_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, mid_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bot_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bot_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, bot_r, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out + idx), sum, vl);
            c_inner += (int)vl;
        }

        const int *row_ptr = matrix + row_base;
        for (c = 1; c < cols - 1; ++c) {
            if (row_ptr[c] != 0) {
                row_nonzero = 1;
                break;
            }
        }

        if (!row_nonzero) {
            break;
        }
        processed++;
    }

    for (c = 0; c < cols; ++c) {
        out[c] = 0;
        out[(rows - 1) * cols + c] = 0;
    }
    for (r = 1; r < rows - 1; ++r) {
        out[r * cols] = 0;
        out[r * cols + (cols - 1)] = 0;
    }

    return processed - 1;
}
