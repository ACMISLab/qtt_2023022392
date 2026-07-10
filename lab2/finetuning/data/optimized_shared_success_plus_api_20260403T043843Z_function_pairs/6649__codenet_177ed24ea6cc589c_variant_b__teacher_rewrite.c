/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6649
 * Dataset record id: teacher::codenet_177ed24ea6cc589c_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_177ed24ea6cc589c_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void block_neighbor_average(const float *input, float *output, int rows, int cols, int block_size)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    int block_row = 0;
    while (block_row < rows) {
        int block_row_end = block_row + block_size;
        if (block_row_end > rows) {
            block_row_end = rows;
        }

        int block_col = 0;
        while (block_col < cols) {
            int block_col_end = block_col + block_size;
            if (block_col_end > cols) {
                block_col_end = cols;
            }

            int row = block_row;
            while (row < block_row_end) {
                int col = block_col;
                while (col < block_col_end) {
                    float sum = 0.0f;
                    int count = 0;

                    int r0 = row - 1;
                    if (r0 < block_row) {
                        r0 = block_row;
                    }
                    int r1 = row + 1;
                    if (r1 >= block_row_end) {
                        r1 = block_row_end - 1;
                    }

                    int r = r0;
                    while (r <= r1) {
                        int c0 = col - 1;
                        if (c0 < block_col) {
                            c0 = block_col;
                        }
                        int c1 = col + 1;
                        if (c1 >= block_col_end) {
                            c1 = block_col_end - 1;
                        }

                        int c = c0;
                        while (c <= c1) {
                            sum += input[r * cols + c];
                            count++;
                            c++;
                        }
                        r++;
                    }

                    output[row * cols + col] = sum / (float)count;
                    col++;
                }
                row++;
            }

            block_col = block_col_end;
        }

        block_row = block_row_end;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighbor_average(const float *input, float *output, int rows, int cols, int block_size)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    const float inv9 = 1.0f / 9.0f;

    int block_row = 0;
    while (block_row < rows) {
        int block_row_end = block_row + block_size;
        if (block_row_end > rows) {
            block_row_end = rows;
        }

        int block_col = 0;
        while (block_col < cols) {
            int block_col_end = block_col + block_size;
            if (block_col_end > cols) {
                block_col_end = cols;
            }

            int row = block_row;
            while (row < block_row_end) {
                int row_can_vector = (row > block_row) && (row + 1 < block_row_end) && (block_col + 1 < block_col_end - 1);
                int col = block_col;

                while (col < block_col_end) {
                    if (row_can_vector && col > block_col && col + 1 < block_col_end) {
                        int inner_end = block_col_end - 1;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_end - col));

                        const float *top_ptr = input + (row - 1) * cols + col;
                        const float *mid_ptr = input + row * cols + col;
                        const float *bot_ptr = input + (row + 1) * cols + col;

                        vfloat32m1_t top_l = __riscv_vle32_v_f32m1(top_ptr - 1, vl);
                        vfloat32m1_t top_m = __riscv_vle32_v_f32m1(top_ptr, vl);
                        vfloat32m1_t top_r = __riscv_vle32_v_f32m1(top_ptr + 1, vl);

                        vfloat32m1_t mid_l = __riscv_vle32_v_f32m1(mid_ptr - 1, vl);
                        vfloat32m1_t mid_m = __riscv_vle32_v_f32m1(mid_ptr, vl);
                        vfloat32m1_t mid_r = __riscv_vle32_v_f32m1(mid_ptr + 1, vl);

                        vfloat32m1_t bot_l = __riscv_vle32_v_f32m1(bot_ptr - 1, vl);
                        vfloat32m1_t bot_m = __riscv_vle32_v_f32m1(bot_ptr, vl);
                        vfloat32m1_t bot_r = __riscv_vle32_v_f32m1(bot_ptr + 1, vl);

                        vfloat32m1_t top_sum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(top_l, top_m, vl), top_r, vl);
                        vfloat32m1_t mid_sum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(mid_l, mid_m, vl), mid_r, vl);
                        vfloat32m1_t bot_sum = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(bot_l, bot_m, vl), bot_r, vl);

                        vfloat32m1_t sum_vec = __riscv_vfadd_vv_f32m1(__riscv_vfadd_vv_f32m1(top_sum, mid_sum, vl), bot_sum, vl);
                        vfloat32m1_t avg_vec = __riscv_vfmul_vf_f32m1(sum_vec, inv9, vl);

                        __riscv_vse32_v_f32m1(output + row * cols + col, avg_vec, vl);
                        col += (int)vl;
                    } else {
                        float sum = 0.0f;
                        int count = 0;

                        int r0 = row - 1;
                        if (r0 < block_row) {
                            r0 = block_row;
                        }
                        int r1 = row + 1;
                        if (r1 >= block_row_end) {
                            r1 = block_row_end - 1;
                        }

                        int r = r0;
                        while (r <= r1) {
                            int c0 = col - 1;
                            if (c0 < block_col) {
                                c0 = block_col;
                            }
                            int c1 = col + 1;
                            if (c1 >= block_col_end) {
                                c1 = block_col_end - 1;
                            }

                            int c = c0;
                            while (c <= c1) {
                                sum += input[r * cols + c];
                                count++;
                                c++;
                            }
                            r++;
                        }

                        output[row * cols + col] = sum / (float)count;
                        col++;
                    }
                }

                row++;
            }

            block_col = block_col_end;
        }

        block_row = block_row_end;
    }
}
