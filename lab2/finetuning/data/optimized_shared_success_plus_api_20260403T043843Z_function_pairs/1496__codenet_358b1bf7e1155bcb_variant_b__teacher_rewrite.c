/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1496
 * Dataset record id: teacher::codenet_358b1bf7e1155bcb_variant_b::grounded_direct_v1
 * sample_id: codenet_358b1bf7e1155bcb_variant_b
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
int has_zero_sum_block(const int *matrix, int rows, int cols, int block_rows, int block_cols, int *column_sums) {
    if (!matrix || !column_sums || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        for (int r = 0; r < block_rows; ++r) {
            sum += matrix[r * cols + c];
        }
        column_sums[c] = sum;
    }

    for (int top = 0; top <= rows - block_rows; ++top) {
        if (top > 0) {
            int remove_row = top - 1;
            int add_row = top + block_rows - 1;
            for (int c = 0; c < cols; ++c) {
                column_sums[c] += matrix[add_row * cols + c] - matrix[remove_row * cols + c];
            }
        }

        int window_sum = 0;
        for (int c = 0; c < block_cols; ++c) {
            window_sum += column_sums[c];
        }
        if (window_sum == 0) {
            return 1;
        }

        for (int left = 0; left < cols - block_cols; ++left) {
            int col_out = left;
            int col_in = left + block_cols;
            window_sum += column_sums[col_in] - column_sums[col_out];
            if (window_sum == 0) {
                return 1;
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int has_zero_sum_block(const int *matrix, int rows, int cols, int block_rows, int block_cols, int *column_sums)
{
    if (!matrix || !column_sums || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }
    if (block_rows > rows || block_cols > cols) {
        return 0;
    }

    const int32_t *mat = (const int32_t *)matrix;
    int32_t *colsum = (int32_t *)column_sums;

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vs = __riscv_vmv_v_x_i32m1(0, vl);
        for (int r = 0; r < block_rows; ++r) {
            const int32_t *rowp = mat + (ptrdiff_t)r * (ptrdiff_t)cols + c;
            vint32m1_t vr = __riscv_vle32_v_i32m1(rowp, vl);
            vs = __riscv_vadd_vv_i32m1(vs, vr, vl);
        }
        __riscv_vse32_v_i32m1(colsum + c, vs, vl);
        c += (int)vl;
    }

    for (int top = 0; top <= rows - block_rows; ++top) {
        if (top > 0) {
            int remove_row = top - 1;
            int add_row = top + block_rows - 1;
            const int32_t *remp0 = mat + (ptrdiff_t)remove_row * (ptrdiff_t)cols;
            const int32_t *addp0 = mat + (ptrdiff_t)add_row * (ptrdiff_t)cols;

            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vcs = __riscv_vle32_v_i32m1(colsum + c, vl);
                vint32m1_t vadd = __riscv_vle32_v_i32m1(addp0 + c, vl);
                vint32m1_t vrem = __riscv_vle32_v_i32m1(remp0 + c, vl);
                vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vadd, vrem, vl);
                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vcs, vdelta, vl);
                __riscv_vse32_v_i32m1(colsum + c, vnew, vl);
                c += (int)vl;
            }
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (int c = 0; c < block_cols; c += (int)vlmax) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(colsum + c, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        }
        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, acc0, vlmax);
        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, red, (size_t)1);
        int window_sum = (int)partial;
        if (window_sum == 0) {
            return 1;
        }

        for (int left = 0; left < cols - block_cols; ++left) {
            int col_out = left;
            int col_in = left + block_cols;
            window_sum += (int)colsum[col_in] - (int)colsum[col_out];
            if (window_sum == 0) {
                return 1;
            }
        }
    }

    return 0;
}
