/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1649
 * Dataset record id: teacher::codenet_3abaa028038b77af_variant_b::grounded_direct_v1
 * sample_id: codenet_3abaa028038b77af_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int query_block_max_2d(const int *matrix, int rows, int cols,
                       int top, int bottom, int left, int right,
                       int block_width, int *row_max_out)
{
    if (!matrix || rows <= 0 || cols <= 0) return 0;
    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom > rows) bottom = rows;
    if (right > cols) right = cols;
    if (top >= bottom || left >= right) return 0;
    if (block_width <= 0) block_width = 1;

    int global_max = matrix[top * cols + left];

    for (int r = top; r < bottom; ++r) {
        const int *row_ptr = matrix + r * cols;
        int row_max = row_ptr[left];
        int c = left;

        for (; c + block_width <= right; c += block_width) {
            const int *blk = row_ptr + c;
            int blk_max = blk[0];

            for (int k = 1; k < block_width; ++k) {
                int v = blk[k];
                if (v > blk_max) blk_max = v;
            }

            if (blk_max > row_max) row_max = blk_max;
        }

        for (; c < right; ++c) {
            int v = row_ptr[c];
            if (v > row_max) row_max = v;
        }

        if (row_max_out) row_max_out[r - top] = row_max;
        if (row_max > global_max) global_max = row_max;
    }

    return global_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int query_block_max_2d(const int *matrix, int rows, int cols, int top, int bottom, int left, int right, int block_width, int *row_max_out)
{
    if (!matrix || rows <= 0 || cols <= 0) return 0;
    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom > rows) bottom = rows;
    if (right > cols) right = cols;
    if (top >= bottom || left >= right) return 0;
    if (block_width <= 0) block_width = 1;

    int global_max = matrix[top * cols + left];

    for (int r = top; r < bottom; ++r) {
        const int32_t *row_ptr = (const int32_t *)(matrix + r * cols + left);
        const int width = right - left;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
        vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(row_ptr[0], vlmax);

        int remaining = width;
        const int32_t *p = row_ptr;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vmaxv = __riscv_vmax_vv_i32m1(vmaxv, v, vl);
            p += vl;
            remaining -= (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(row_ptr[0], vlmax);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
        int row_max = (int)__riscv_vmv_x_s_i32m1_i32(vred);

        if (row_max_out) row_max_out[r - top] = row_max;
        if (row_max > global_max) global_max = row_max;
    }

    return global_max;
}
