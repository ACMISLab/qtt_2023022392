/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6720
 * Dataset record id: teacher::codenet_343a479c35b05b36_variant_b::grounded_direct_v1
 * sample_id: codenet_343a479c35b05b36_variant_b
 * split: val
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
void apply_tile_neighborhood_bias(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w, int tile_index, int delta)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || tile_index < 0) {
        return;
    }

    int block_row = 0;
    int block_col = 0;
    int counter = 0;

    while (counter < tile_index && block_row < rows) {
        block_col += tile_w;
        if (block_col >= cols) {
            block_col = 0;
            block_row += tile_h;
        }
        counter++;
    }

    if (block_row >= rows) {
        return;
    }

    int row_end = block_row + tile_h;
    if (row_end > rows) {
        row_end = rows;
    }

    int col_end = block_col + tile_w;
    if (col_end > cols) {
        col_end = cols;
    }

    for (int r = block_row; r < row_end; ++r) {
        for (int c = block_col; c < col_end; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src[rr * cols + cc];
                }
            }

            dst[r * cols + c] = sum + delta;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void apply_tile_neighborhood_bias(const int *src, int *dst, int rows, int cols, int tile_h, int tile_w, int tile_index, int delta)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || tile_index < 0) {
        return;
    }

    int block_row = 0;
    int block_col = 0;
    int counter = 0;

    while (counter < tile_index && block_row < rows) {
        block_col += tile_w;
        if (block_col >= cols) {
            block_col = 0;
            block_row += tile_h;
        }
        counter++;
    }

    if (block_row >= rows) {
        return;
    }

    int row_end = block_row + tile_h;
    if (row_end > rows) {
        row_end = rows;
    }

    int col_end = block_col + tile_w;
    if (col_end > cols) {
        col_end = cols;
    }

    const int32_t *src32 = (const int32_t *)src;
    int32_t *dst32 = (int32_t *)dst;

    for (int r = block_row; r < row_end; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        const int have_up = (r > 0);
        const int have_down = (r + 1 < rows);
        const int32_t *rowp_up = have_up ? (src32 + (r - 1) * cols) : (const int32_t *)0;
        const int32_t *rowp_mid = src32 + r * cols;
        const int32_t *rowp_dn = have_down ? (src32 + (r + 1) * cols) : (const int32_t *)0;
        int32_t *dstrow = dst32 + r * cols;

        int c_vec_start = block_col;
        if (c_vec_start < 1) c_vec_start = 1;

        int c_vec_end = col_end;
        if (c_vec_end > cols - 1) c_vec_end = cols - 1;

        int c = block_col;

        for (; c < col_end && c < c_vec_start; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src[rr * cols + cc];
                }
            }
            dst[r * cols + c] = sum + delta;
        }

        if (cols > 2) {
            c = c_vec_start;
            while (c < c_vec_end) {
                size_t avl = (size_t)(c_vec_end - c);
                int max_vl_right_safe = (cols - 1) - c;
                if ((size_t)max_vl_right_safe < avl) avl = (size_t)max_vl_right_safe;
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

                if (have_up) {
                    vint32m1_t a0 = __riscv_vle32_v_i32m1(rowp_up + c - 1, vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1(rowp_up + c, vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1(rowp_up + c + 1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, a2, vl);
                }

                {
                    vint32m1_t b0 = __riscv_vle32_v_i32m1(rowp_mid + c - 1, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(rowp_mid + c, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(rowp_mid + c + 1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);
                }

                if (have_down) {
                    vint32m1_t c0v = __riscv_vle32_v_i32m1(rowp_dn + c - 1, vl);
                    vint32m1_t c1v = __riscv_vle32_v_i32m1(rowp_dn + c, vl);
                    vint32m1_t c2v = __riscv_vle32_v_i32m1(rowp_dn + c + 1, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, c0v, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, c1v, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, c2v, vl);
                }

                sumv = __riscv_vadd_vx_i32m1(sumv, (int32_t)delta, vl);
                __riscv_vse32_v_i32m1(dstrow + c, sumv, vl);

                c += (int)vl;
            }
        } else {
            c = c_vec_end;
        }

        for (; c < col_end; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += src[rr * cols + cc];
                }
            }
            dst[r * cols + c] = sum + delta;
        }
    }
}
