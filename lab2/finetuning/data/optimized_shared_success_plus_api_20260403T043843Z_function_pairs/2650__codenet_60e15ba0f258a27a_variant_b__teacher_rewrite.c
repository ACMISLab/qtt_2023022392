/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2650
 * Dataset record id: teacher::codenet_60e15ba0f258a27a_variant_b::grounded_direct_v1
 * sample_id: codenet_60e15ba0f258a27a_variant_b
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
int block_neighbor_accumulate(const int *matrix, int rows, int cols, int stride,
                              int block_rows, int block_cols,
                              int *result, int result_stride) {
    int tile_r, tile_c, r, c, rr, cc;
    int written = 0;

    if (!matrix || !result || rows <= 0 || cols <= 0 || stride < cols || result_stride < cols) {
        return 0;
    }
    if (block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    for (tile_r = 0; tile_r < rows; tile_r += block_rows) {
        int r_end = tile_r + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (tile_c = 0; tile_c < cols; tile_c += block_cols) {
            int c_end = tile_c + block_cols;
            long long block_sum = 0;
            int block_h, block_w;
            long long block_mean;

            if (c_end > cols) {
                c_end = cols;
            }

            for (r = tile_r; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride;
                for (c = tile_c; c < c_end; ++c) {
                    block_sum += row_ptr[c];
                }
            }

            block_h = r_end - tile_r;
            block_w = c_end - tile_c;
            block_mean = (block_h > 0 && block_w > 0) ? (block_sum / (long long)(block_h * block_w)) : 0;

            for (r = tile_r; r < r_end; ++r) {
                for (c = tile_c; c < c_end; ++c) {
                    int rr_start = (r > 0) ? (r - 1) : r;
                    int rr_end = (r + 1 < rows) ? (r + 1) : r;
                    int cc_start = (c > 0) ? (c - 1) : c;
                    int cc_end = (c + 1 < cols) ? (c + 1) : c;
                    long long neighbor_sum = 0;

                    for (rr = rr_start; rr <= rr_end; ++rr) {
                        const int *nrow = matrix + rr * stride;
                        for (cc = cc_start; cc <= cc_end; ++cc) {
                            neighbor_sum += nrow[cc];
                        }
                    }

                    result[r * result_stride + c] = (int)(neighbor_sum + block_mean - matrix[r * stride + c]);
                    ++written;
                }
            }
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighbor_accumulate(const int *matrix, int rows, int cols, int stride, int block_rows, int block_cols, int *result, int result_stride)
{
    int tile_r, tile_c, r, c, rr, cc;
    int written = 0;

    if (!matrix || !result || rows <= 0 || cols <= 0 || stride < cols || result_stride < cols) {
        return 0;
    }
    if (block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    for (tile_r = 0; tile_r < rows; tile_r += block_rows) {
        int r_end = tile_r + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (tile_c = 0; tile_c < cols; tile_c += block_cols) {
            int c_end = tile_c + block_cols;
            long long block_sum = 0;
            int block_h, block_w;
            long long block_mean;

            if (c_end > cols) {
                c_end = cols;
            }

            for (r = tile_r; r < r_end; ++r) {
                const int *row_ptr = matrix + r * stride;
                for (c = tile_c; c < c_end; ++c) {
                    block_sum += row_ptr[c];
                }
            }

            block_h = r_end - tile_r;
            block_w = c_end - tile_c;
            block_mean = (block_h > 0 && block_w > 0) ? (block_sum / (long long)(block_h * block_w)) : 0;

            for (r = tile_r; r < r_end; ++r) {
                const int *row_cur = matrix + r * stride;
                int *out_row = result + r * result_stride;
                int vec_start = tile_c > 0 ? tile_c : 1;
                int vec_end = c_end < (cols - 1) ? c_end : (cols - 1);

                for (c = tile_c; c < vec_start; ++c) {
                    int rr_start = (r > 0) ? (r - 1) : r;
                    int rr_end = (r + 1 < rows) ? (r + 1) : r;
                    int cc_start = (c > 0) ? (c - 1) : c;
                    int cc_end = (c + 1 < cols) ? (c + 1) : c;
                    long long neighbor_sum = 0;

                    for (rr = rr_start; rr <= rr_end; ++rr) {
                        const int *nrow = matrix + rr * stride;
                        for (cc = cc_start; cc <= cc_end; ++cc) {
                            neighbor_sum += nrow[cc];
                        }
                    }

                    out_row[c] = (int)(neighbor_sum + block_mean - row_cur[c]);
                    ++written;
                }

                c = vec_start;
                while (c < vec_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    if (r > 0) {
                        const int *row_up = matrix + (r - 1) * stride;
                        vint32m1_t up_l = __riscv_vle32_v_i32m1(row_up + c - 1, vl);
                        vint32m1_t up_m = __riscv_vle32_v_i32m1(row_up + c, vl);
                        vint32m1_t up_r = __riscv_vle32_v_i32m1(row_up + c + 1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, up_l, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, up_m, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, up_r, vl);
                    }

                    {
                        vint32m1_t cur_l = __riscv_vle32_v_i32m1(row_cur + c - 1, vl);
                        vint32m1_t cur_m = __riscv_vle32_v_i32m1(row_cur + c, vl);
                        vint32m1_t cur_r = __riscv_vle32_v_i32m1(row_cur + c + 1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, cur_l, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, cur_m, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, cur_r, vl);
                    }

                    if (r + 1 < rows) {
                        const int *row_dn = matrix + (r + 1) * stride;
                        vint32m1_t dn_l = __riscv_vle32_v_i32m1(row_dn + c - 1, vl);
                        vint32m1_t dn_m = __riscv_vle32_v_i32m1(row_dn + c, vl);
                        vint32m1_t dn_r = __riscv_vle32_v_i32m1(row_dn + c + 1, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, dn_l, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, dn_m, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, dn_r, vl);
                    }

                    {
                        vint32m1_t mean_v = __riscv_vmv_v_x_i32m1((int)block_mean, vl);
                        vint32m1_t center_v = __riscv_vle32_v_i32m1(row_cur + c, vl);
                        vint32m1_t vout = __riscv_vadd_vv_i32m1(vsum, mean_v, vl);
                        vout = __riscv_vsub_vv_i32m1(vout, center_v, vl);
                        __riscv_vse32_v_i32m1(out_row + c, vout, vl);
                        written += (int)vl;
                    }

                    c += (int)vl;
                }

                for (; c < c_end; ++c) {
                    int rr_start = (r > 0) ? (r - 1) : r;
                    int rr_end = (r + 1 < rows) ? (r + 1) : r;
                    int cc_start = (c > 0) ? (c - 1) : c;
                    int cc_end = (c + 1 < cols) ? (c + 1) : c;
                    long long neighbor_sum = 0;

                    for (rr = rr_start; rr <= rr_end; ++rr) {
                        const int *nrow = matrix + rr * stride;
                        for (cc = cc_start; cc <= cc_end; ++cc) {
                            neighbor_sum += nrow[cc];
                        }
                    }

                    out_row[c] = (int)(neighbor_sum + block_mean - row_cur[c]);
                    ++written;
                }
            }
        }
    }

    return written;
}
