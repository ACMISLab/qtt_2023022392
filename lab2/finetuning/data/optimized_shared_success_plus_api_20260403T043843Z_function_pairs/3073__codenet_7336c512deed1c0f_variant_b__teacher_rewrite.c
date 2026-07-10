/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3073
 * Dataset record id: teacher::codenet_7336c512deed1c0f_variant_b::grounded_direct_v1
 * sample_id: codenet_7336c512deed1c0f_variant_b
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
int layered_window_sum(const int *grid, int rows, int cols, int anchor_row, int anchor_col, int radius) {
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    if (anchor_row < 0) {
        anchor_row = 0;
    } else if (anchor_row >= rows) {
        anchor_row = rows - 1;
    }

    if (anchor_col < 0) {
        anchor_col = 0;
    } else if (anchor_col >= cols) {
        anchor_col = cols - 1;
    }

    int limit = radius;
    if (limit > 9) {
        limit = 9;
    }

    int total = 0;
    for (int d = 0; d <= limit; ++d) {
        int top = anchor_row - d;
        int bottom = anchor_row + d;
        int left = anchor_col - d;
        int right = anchor_col + d;

        if (top < 0) top = 0;
        if (bottom >= rows) bottom = rows - 1;
        if (left < 0) left = 0;
        if (right >= cols) right = cols - 1;

        for (int r = top; r <= bottom; ++r) {
            int row_offset = r * cols;
            for (int c = left; c <= right; ++c) {
                total += grid[row_offset + c];
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int layered_window_sum(const int *grid, int rows, int cols, int anchor_row, int anchor_col, int radius)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    if (anchor_row < 0) {
        anchor_row = 0;
    } else if (anchor_row >= rows) {
        anchor_row = rows - 1;
    }

    if (anchor_col < 0) {
        anchor_col = 0;
    } else if (anchor_col >= cols) {
        anchor_col = cols - 1;
    }

    int limit = radius;
    if (limit > 9) {
        limit = 9;
    }

    int total = 0;
    for (int d = 0; d <= limit; ++d) {
        int top = anchor_row - d;
        int bottom = anchor_row + d;
        int left = anchor_col - d;
        int right = anchor_col + d;

        if (top < 0) top = 0;
        if (bottom >= rows) bottom = rows - 1;
        if (left < 0) left = 0;
        if (right >= cols) right = cols - 1;

        const int width = right - left + 1;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
        const int vec = width - (width % (int)vlmax);

        for (int r = top; r <= bottom; ++r) {
            int row_offset = r * cols;
            const int32_t *p = (const int32_t *)(grid + row_offset + left);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            int c = 0;
            for (; c < vec; c += (int)vlmax) {
                const size_t vl = vlmax;
                vint32m1_t v = __riscv_vle32_v_i32m1(p + c, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            int32_t row_sum = 0;
            __riscv_vse32_v_i32m1(&row_sum, vsum, 1);
            for (; c < width; ++c) {
                row_sum += p[c];
            }
            total += (int)row_sum;
        }
    }

    return total;
}
