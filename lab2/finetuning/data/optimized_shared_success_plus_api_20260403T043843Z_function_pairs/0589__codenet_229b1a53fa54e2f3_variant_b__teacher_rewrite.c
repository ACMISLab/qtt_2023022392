/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0589
 * Dataset record id: teacher::codenet_229b1a53fa54e2f3_variant_b::minimal_main_loop_v1
 * sample_id: codenet_229b1a53fa54e2f3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int find_matrix_value_window_sum(const int *matrix, int rows, int cols, int target, int radius, int *out_row, int *out_col) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int low_row = 0;
    int high_row = rows - 1;
    int row = -1;

    while (low_row <= high_row) {
        int mid_row = low_row + (high_row - low_row) / 2;
        const int *mid_ptr = matrix + mid_row * cols;
        int first = mid_ptr[0];
        int last = mid_ptr[cols - 1];

        if (target < first) {
            high_row = mid_row - 1;
        } else if (target > last) {
            low_row = mid_row + 1;
        } else {
            row = mid_row;
            break;
        }
    }

    if (row < 0) {
        return -1;
    }

    const int *row_ptr = matrix + row * cols;
    int low_col = 0;
    int high_col = cols - 1;
    int col = -1;

    while (low_col <= high_col) {
        int mid_col = low_col + (high_col - low_col) / 2;
        int value = row_ptr[mid_col];

        if (value == target) {
            col = mid_col;
            break;
        } else if (target < value) {
            high_col = mid_col - 1;
        } else {
            low_col = mid_col + 1;
        }
    }

    if (col < 0) {
        return -1;
    }

    if (out_row != 0) {
        *out_row = row;
    }
    if (out_col != 0) {
        *out_col = col;
    }

    int r0 = row - radius;
    int r1 = row + radius;
    int c0 = col - radius;
    int c1 = col + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    int sum = 0;
    int r = r0;
    while (r <= r1) {
        const int *base = matrix + r * cols;
        int c = c0;
        while (c <= c1) {
            sum += base[c];
            c++;
        }
        r++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_matrix_value_window_sum(const int *matrix, int rows, int cols, int target, int radius, int *out_row, int *out_col)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return -1;
    }

    int low_row = 0;
    int high_row = rows - 1;
    int row = -1;

    while (low_row <= high_row) {
        int mid_row = low_row + (high_row - low_row) / 2;
        const int *mid_ptr = matrix + mid_row * cols;
        int first = mid_ptr[0];
        int last = mid_ptr[cols - 1];

        if (target < first) {
            high_row = mid_row - 1;
        } else if (target > last) {
            low_row = mid_row + 1;
        } else {
            row = mid_row;
            break;
        }
    }

    if (row < 0) {
        return -1;
    }

    const int *row_ptr = matrix + row * cols;
    int low_col = 0;
    int high_col = cols - 1;
    int col = -1;

    while (low_col <= high_col) {
        int mid_col = low_col + (high_col - low_col) / 2;
        int value = row_ptr[mid_col];

        if (value == target) {
            col = mid_col;
            break;
        } else if (target < value) {
            high_col = mid_col - 1;
        } else {
            low_col = mid_col + 1;
        }
    }

    if (col < 0) {
        return -1;
    }

    if (out_row != 0) {
        *out_row = row;
    }
    if (out_col != 0) {
        *out_col = col;
    }

    int r0 = row - radius;
    int r1 = row + radius;
    int c0 = col - radius;
    int c1 = col + radius;

    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 >= cols) c1 = cols - 1;

    int sum = 0;
    int remaining = c1 - c0 + 1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t partial[1];

    int r = r0;
    while (r <= r1) {
        const int *base = matrix + r * cols + c0;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int offset = 0;
        while (offset < remaining) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - offset));
            vint32m1_t v = __riscv_vle32_v_i32m1(base + offset, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            offset += (int)vl;
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1(partial, vred, vl1);
        sum += (int)partial[0];
        r++;
    }

    return sum;
}
