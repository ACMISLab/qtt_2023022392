/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6136
 * Dataset record id: teacher::codenet_87ba4014c997307a_variant_b::whitelist_strict_v1
 * sample_id: codenet_87ba4014c997307a_variant_b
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
int query_blocked_max_2d(const int *matrix, int rows, int cols,
                         int top, int left, int bottom, int right,
                         int block_h, int block_w,
                         int *block_max_buffer) {
    if (!matrix || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom > rows) bottom = rows;
    if (right > cols) right = cols;
    if (top >= bottom || left >= right) {
        return 0;
    }

    if (block_h < 1) block_h = 1;
    if (block_w < 1) block_w = 1;

    int global_max = matrix[top * cols + left];
    int block_count = 0;

    for (int br = top; br < bottom; br += block_h) {
        int br_end = br + block_h;
        if (br_end > bottom) br_end = bottom;

        for (int bc = left; bc < right; bc += block_w) {
            int bc_end = bc + block_w;
            if (bc_end > right) bc_end = right;

            int block_max = matrix[br * cols + bc];
            for (int r = br; r < br_end; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = bc; c < bc_end; ++c) {
                    int v = row_ptr[c];
                    if (v > block_max) {
                        block_max = v;
                    }
                }
            }

            if (block_max > global_max) {
                global_max = block_max;
            }
            if (block_max_buffer) {
                block_max_buffer[block_count] = block_max;
            }
            ++block_count;
        }
    }

    if (block_max_buffer && block_count > 1) {
        int active = block_count;
        while (active > 1) {
            int write = 0;
            for (int read = 0; read + 1 < active; read += 2) {
                int a = block_max_buffer[read];
                int b = block_max_buffer[read + 1];
                block_max_buffer[write++] = (a > b) ? a : b;
            }
            if (active & 1) {
                block_max_buffer[write++] = block_max_buffer[active - 1];
            }
            active = write;
        }
        global_max = block_max_buffer[0];
    }

    return global_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int query_blocked_max_2d(const int *matrix, int rows, int cols, int top, int left, int bottom, int right, int block_h, int block_w, int *block_max_buffer)
{
    if (!matrix || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (top < 0) top = 0;
    if (left < 0) left = 0;
    if (bottom > rows) bottom = rows;
    if (right > cols) right = cols;
    if (top >= bottom || left >= right) {
        return 0;
    }

    if (block_h < 1) block_h = 1;
    if (block_w < 1) block_w = 1;

    int global_max = matrix[top * cols + left];
    int block_count = 0;

    for (int br = top; br < bottom; br += block_h) {
        int br_end = br + block_h;
        if (br_end > bottom) br_end = bottom;

        for (int bc = left; bc < right; bc += block_w) {
            int bc_end = bc + block_w;
            if (bc_end > right) bc_end = right;

            const int width = bc_end - bc;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);

            for (int r = br; r < br_end; ++r) {
                const int *row_ptr = matrix + r * cols + bc;
                int c = 0;
                for (; c + (int)vlmax <= width; c += (int)vlmax) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vlmax);
                    vacc = __riscv_vmax_vv_i32m1(vacc, v, vlmax);
                }
                if (c < width) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vacc = __riscv_vmax_vv_i32m1(vacc, v, vl);
                }
            }

            vint32m1_t init = __riscv_vmv_v_x_i32m1((-2147483647 - 1), vlmax);
            vint32m1_t vres = __riscv_vredmax_vs_i32m1_i32m1(vacc, init, vlmax);
            int block_max = __riscv_vmv_x_s_i32m1_i32(vres);

            if (block_max > global_max) {
                global_max = block_max;
            }
            if (block_max_buffer) {
                block_max_buffer[block_count] = block_max;
            }
            ++block_count;
        }
    }

    if (block_max_buffer && block_count > 1) {
        int active = block_count;
        while (active > 1) {
            int write = 0;
            for (int read = 0; read + 1 < active; read += 2) {
                int a = block_max_buffer[read];
                int b = block_max_buffer[read + 1];
                block_max_buffer[write++] = (a > b) ? a : b;
            }
            if (active & 1) {
                block_max_buffer[write++] = block_max_buffer[active - 1];
            }
            active = write;
        }
        global_max = block_max_buffer[0];
    }

    return global_max;
}
