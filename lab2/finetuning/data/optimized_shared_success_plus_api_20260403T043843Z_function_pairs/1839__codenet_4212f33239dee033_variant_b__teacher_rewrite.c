/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1839
 * Dataset record id: teacher::codenet_4212f33239dee033_variant_b::grounded_direct_v1
 * sample_id: codenet_4212f33239dee033_variant_b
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
int count_dense_blocks(int *matrix, int rows, int cols, int block_h, int block_w, int last_block_row, int limit_block_row, int threshold) {
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    if (block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    if (last_block_row < 0) {
        last_block_row = 0;
    }
    if (limit_block_row >= block_rows) {
        limit_block_row = block_rows - 1;
    }
    if (limit_block_row < 0) {
        return 0;
    }

    int count = 0;
    for (int br = 0; br <= limit_block_row; ++br) {
        int r0 = br * block_h;
        for (int bc = 0; bc < block_cols; ++bc) {
            int c0 = bc * block_w;
            int sum = 0;

            for (int r = 0; r < block_h; ++r) {
                int row_base = (r0 + r) * cols;
                for (int c = 0; c < block_w; ++c) {
                    sum += matrix[row_base + c0 + c];
                }
            }

            if (sum < threshold) {
                continue;
            }

            count++;

            int start_mul = (last_block_row + br) / (br + 1);
            if (start_mul < 2) {
                start_mul = 2;
            }

            for (int m = start_mul; (br + 1) * m - 1 <= limit_block_row; ++m) {
                int tbr = (br + 1) * m - 1;
                int tr0 = tbr * block_h;

                for (int tbc = bc; tbc < block_cols; tbc += (bc + 1)) {
                    int tc0 = tbc * block_w;
                    for (int r = 0; r < block_h; ++r) {
                        int row_base = (tr0 + r) * cols;
                        for (int c = 0; c < block_w; ++c) {
                            matrix[row_base + tc0 + c] = 0;
                        }
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_dense_blocks(int *matrix, int rows, int cols, int block_h, int block_w, int last_block_row, int limit_block_row, int threshold)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    int block_rows = rows / block_h;
    int block_cols = cols / block_w;
    if (block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    if (last_block_row < 0) {
        last_block_row = 0;
    }
    if (limit_block_row >= block_rows) {
        limit_block_row = block_rows - 1;
    }
    if (limit_block_row < 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)block_w);
    int vec_w = (int)vl;
    if (vec_w <= 0) {
        vec_w = 1;
    }
    int c_vec_end = block_w - (block_w % vec_w);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

    int count = 0;

    for (int br = 0; br <= limit_block_row; ++br) {
        int r0 = br * block_h;

        for (int bc = 0; bc < block_cols; ++bc) {
            int c0 = bc * block_w;
            vint32m1_t vacc = vzero;
            int sum_tail = 0;

            for (int r = 0; r < block_h; ++r) {
                int row_base = (r0 + r) * cols + c0;
                const int32_t *row_ptr = (const int32_t *)(matrix + row_base);

                for (int c = 0; c < c_vec_end; c += vec_w) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }
                for (int c = c_vec_end; c < block_w; ++c) {
                    sum_tail += (int)row_ptr[c];
                }
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
            int32_t sum_vec = 0;
            __riscv_vse32_v_i32m1(&sum_vec, red, __riscv_vsetvl_e32m1(1));
            int sum = (int)sum_vec + sum_tail;

            if (sum < threshold) {
                continue;
            }

            count++;

            int start_mul = (last_block_row + br) / (br + 1);
            if (start_mul < 2) {
                start_mul = 2;
            }

            for (int m = start_mul; (br + 1) * m - 1 <= limit_block_row; ++m) {
                int tbr = (br + 1) * m - 1;
                int tr0 = tbr * block_h;

                for (int tbc = bc; tbc < block_cols; tbc += (bc + 1)) {
                    int tc0 = tbc * block_w;

                    for (int r = 0; r < block_h; ++r) {
                        int row_base = (tr0 + r) * cols + tc0;
                        int32_t *row_ptr = (int32_t *)(matrix + row_base);
                        for (int c = 0; c < c_vec_end; c += vec_w) {
                            __riscv_vse32_v_i32m1(row_ptr + c, vzero, vl);
                        }
                        for (int c = c_vec_end; c < block_w; ++c) {
                            row_ptr[c] = 0;
                        }
                    }
                }
            }
        }
    }

    return count;
}
