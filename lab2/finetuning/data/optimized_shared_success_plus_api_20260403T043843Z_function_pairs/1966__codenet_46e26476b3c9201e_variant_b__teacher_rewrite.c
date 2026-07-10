/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1966
 * Dataset record id: teacher::codenet_46e26476b3c9201e_variant_b::grounded_direct_v1
 * sample_id: codenet_46e26476b3c9201e_variant_b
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
int find_first_block_above_threshold(const int *matrix, int rows, int cols,
                                     int block_h, int block_w, int threshold,
                                     int *out_row, int *out_col) {
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols) {
        return -1;
    }

    for (int r = 0; r <= rows - block_h; ++r) {
        for (int c = 0; c <= cols - block_w; ++c) {
            int sum = 0;
            for (int br = 0; br < block_h; ++br) {
                int base = (r + br) * cols + c;
                for (int bc = 0; bc < block_w; ++bc) {
                    sum += matrix[base + bc];
                }
            }

            if (sum >= threshold) {
                if (out_row) {
                    *out_row = r;
                }
                if (out_col) {
                    *out_col = c;
                }
                return r * cols + c;
            }
        }
    }

    if (out_row) {
        *out_row = -1;
    }
    if (out_col) {
        *out_col = -1;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_first_block_above_threshold(const int *matrix, int rows, int cols, int block_h, int block_w, int threshold, int *out_row, int *out_col)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols) {
        return -1;
    }

    const int row_limit = rows - block_h;
    const int col_limit = cols - block_w;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t reduce_buf[1];

    for (int r = 0; r <= row_limit; ++r) {
        for (int c = 0; c <= col_limit; ++c) {
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int br = 0; br < block_h; ++br) {
                const int32_t *row_ptr = (const int32_t *)(matrix + (r + br) * cols + c);
                int remaining = block_w;
                int bc = 0;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + bc, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    bc += (int)vl;
                    remaining -= (int)vl;
                }
            }

            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
            __riscv_vse32_v_i32m1(reduce_buf, vred, vl1);
            int sum = (int)reduce_buf[0];

            if (sum >= threshold) {
                if (out_row) {
                    *out_row = r;
                }
                if (out_col) {
                    *out_col = c;
                }
                return r * cols + c;
            }
        }
    }

    if (out_row) {
        *out_row = -1;
    }
    if (out_col) {
        *out_col = -1;
    }
    return -1;
}
