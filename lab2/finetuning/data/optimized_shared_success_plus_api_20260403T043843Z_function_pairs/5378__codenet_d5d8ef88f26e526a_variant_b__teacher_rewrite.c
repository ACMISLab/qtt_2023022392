/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5378
 * Dataset record id: teacher::codenet_d5d8ef88f26e526a_variant_b::grounded_direct_v1
 * sample_id: codenet_d5d8ef88f26e526a_variant_b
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
void blocked_cross_average(int rows, int cols, const int *src, int *dst, int block_rows, int block_cols)
{
    int br, bc, r, c;

    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                int row_base = r * cols;
                for (c = bc; c < c_end; ++c) {
                    int sum = src[row_base + c];
                    int count = 1;

                    if (r > 0) {
                        sum += src[(r - 1) * cols + c];
                        ++count;
                    }
                    if (r + 1 < rows) {
                        sum += src[(r + 1) * cols + c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += src[row_base + (c - 1)];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += src[row_base + (c + 1)];
                        ++count;
                    }

                    dst[row_base + c] = sum / count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_cross_average(int rows, int cols, const int *src, int *dst, int block_rows, int block_cols)
{
    int br, bc, r, c;

    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    for (br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                int row_base = r * cols;
                const int *row_ptr = src + row_base;
                int *dst_ptr = dst + row_base;
                int has_up = (r > 0);
                int has_down = (r + 1 < rows);
                const int *up_ptr = has_up ? (src + (r - 1) * cols) : (const int *)0;
                const int *down_ptr = has_down ? (src + (r + 1) * cols) : (const int *)0;

                int vec_start = bc < 1 ? 1 : bc;
                int vec_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                for (c = bc; c < vec_start; ++c) {
                    int sum = row_ptr[c];
                    int count = 1;

                    if (has_up) {
                        sum += up_ptr[c];
                        ++count;
                    }
                    if (has_down) {
                        sum += down_ptr[c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += row_ptr[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += row_ptr[c + 1];
                        ++count;
                    }

                    dst_ptr[c] = sum / count;
                }

                c = vec_start;
                if (c < vec_end) {
                    int count_mid = 3 + has_up + has_down;

                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));
                        vint32m1_t v_sum = __riscv_vle32_v_i32m1(row_ptr + c, vl);

                        if (has_up) {
                            vint32m1_t v_up = __riscv_vle32_v_i32m1(up_ptr + c, vl);
                            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up, vl);
                        }
                        if (has_down) {
                            vint32m1_t v_down = __riscv_vle32_v_i32m1(down_ptr + c, vl);
                            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_down, vl);
                        }

                        vint32m1_t v_left = __riscv_vle32_v_i32m1(row_ptr + c - 1, vl);
                        vint32m1_t v_right = __riscv_vle32_v_i32m1(row_ptr + c + 1, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                        v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                        vint32m1_t v_avg = __riscv_vdiv_vx_i32m1(v_sum, count_mid, vl);
                        __riscv_vse32_v_i32m1(dst_ptr + c, v_avg, vl);

                        c += (int)vl;
                    }
                }

                for (; c < c_end; ++c) {
                    int sum = row_ptr[c];
                    int count = 1;

                    if (has_up) {
                        sum += up_ptr[c];
                        ++count;
                    }
                    if (has_down) {
                        sum += down_ptr[c];
                        ++count;
                    }
                    if (c > 0) {
                        sum += row_ptr[c - 1];
                        ++count;
                    }
                    if (c + 1 < cols) {
                        sum += row_ptr[c + 1];
                        ++count;
                    }

                    dst_ptr[c] = sum / count;
                }
            }
        }
    }
}
