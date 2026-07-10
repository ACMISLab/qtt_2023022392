/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5079
 * Dataset record id: teacher::codenet_c760f4b5c8f919cc_variant_b::grounded_direct_v1
 * sample_id: codenet_c760f4b5c8f919cc_variant_b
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
int analyze_matrix_order_blocks(const int *b, const int *c, int rows, int cols, int block_size, int *block_penalty) {
    if (!b || !c || !block_penalty || rows <= 0 || cols <= 0 || block_size <= 0) {
        return -1;
    }

    int blocks_per_row = (cols + block_size - 1) / block_size;
    int total_penalty = 0;

    for (int br = 0; br < rows; br += block_size) {
        int row_end = br + block_size;
        if (row_end > rows) {
            row_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int col_end = bc + block_size;
            if (col_end > cols) {
                col_end = cols;
            }

            int penalty = 0;

            for (int r = br; r < row_end; ++r) {
                int base = r * cols;
                for (int col = bc + 1; col < col_end; ++col) {
                    int idx = base + col;
                    if (b[idx] < b[idx - 1]) {
                        penalty += b[idx - 1] - b[idx];
                    }
                }
            }

            for (int col = bc; col < col_end; ++col) {
                for (int r = br + 1; r < row_end; ++r) {
                    int idx = r * cols + col;
                    if (c[idx] < c[idx - cols]) {
                        penalty += c[idx - cols] - c[idx];
                    }
                }
            }

            int block_row = br / block_size;
            int block_col = bc / block_size;
            int block_idx = block_row * blocks_per_row + block_col;
            block_penalty[block_idx] = penalty;
            total_penalty += penalty;
        }
    }

    return total_penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_matrix_order_blocks(const int *b, const int *c, int rows, int cols, int block_size, int *block_penalty)
{
    if (!b || !c || !block_penalty || rows <= 0 || cols <= 0 || block_size <= 0) {
        return -1;
    }

    int blocks_per_row = (cols + block_size - 1) / block_size;
    int total_penalty = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    int red_buf[1];

    for (int br = 0; br < rows; br += block_size) {
        int row_end = br + block_size;
        if (row_end > rows) {
            row_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int col_end = bc + block_size;
            if (col_end > cols) {
                col_end = cols;
            }

            vint32m1_t vacc_h = vzero_max;
            int len_h = col_end - (bc + 1);
            if (len_h > 0) {
                for (int r = br; r < row_end; ++r) {
                    int base = r * cols + bc;
                    int processed = 0;
                    while (processed < len_h) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len_h - processed));
                        const int *prev_ptr = b + base + processed;
                        const int *curr_ptr = prev_ptr + 1;

                        vint32m1_t prev_v = __riscv_vle32_v_i32m1(prev_ptr, vl);
                        vint32m1_t curr_v = __riscv_vle32_v_i32m1(curr_ptr, vl);
                        vint32m1_t diff_v = __riscv_vsub_vv_i32m1(prev_v, curr_v, vl);
                        diff_v = __riscv_vmax_vx_i32m1(diff_v, 0, vl);
                        vacc_h = __riscv_vadd_vv_i32m1(vacc_h, diff_v, vl);

                        processed += (int)vl;
                    }
                }
            }

            vint32m1_t vacc_v = vzero_max;
            int len_v = col_end - bc;
            if ((row_end - br) > 1 && len_v > 0) {
                for (int r = br + 1; r < row_end; ++r) {
                    int prev_base = (r - 1) * cols + bc;
                    int curr_base = r * cols + bc;
                    int processed = 0;

                    while (processed < len_v) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len_v - processed));
                        const int *prev_ptr = c + prev_base + processed;
                        const int *curr_ptr = c + curr_base + processed;

                        vint32m1_t prev_v = __riscv_vle32_v_i32m1(prev_ptr, vl);
                        vint32m1_t curr_v = __riscv_vle32_v_i32m1(curr_ptr, vl);
                        vint32m1_t diff_v = __riscv_vsub_vv_i32m1(prev_v, curr_v, vl);
                        diff_v = __riscv_vmax_vx_i32m1(diff_v, 0, vl);
                        vacc_v = __riscv_vadd_vv_i32m1(vacc_v, diff_v, vl);

                        processed += (int)vl;
                    }
                }
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc_h, vzero_max, vlmax);
            __riscv_vse32_v_i32m1(red_buf, red, 1);
            int penalty = red_buf[0];
            red = __riscv_vredsum_vs_i32m1_i32m1(vacc_v, vzero_max, vlmax);
            __riscv_vse32_v_i32m1(red_buf, red, 1);
            penalty += red_buf[0];

            int block_row = br / block_size;
            int block_col = bc / block_size;
            int block_idx = block_row * blocks_per_row + block_col;
            block_penalty[block_idx] = penalty;
            total_penalty += penalty;
        }
    }

    return total_penalty;
}
