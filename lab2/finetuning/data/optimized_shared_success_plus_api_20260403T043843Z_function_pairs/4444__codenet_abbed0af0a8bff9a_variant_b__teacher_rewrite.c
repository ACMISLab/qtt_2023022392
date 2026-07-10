/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4444
 * Dataset record id: teacher::codenet_abbed0af0a8bff9a_variant_b::grounded_direct_v1
 * sample_id: codenet_abbed0af0a8bff9a_variant_b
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
void neighborhood_block_rank(const int *input, int *output, int rows, int cols, int tile_h, int tile_w)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = tr; r < r_end; ++r) {
                for (int c = tc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        int row_base = rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[row_base + cc];
                        }
                    }
                    output[r * cols + c] = sum;
                }
            }

            for (int r = tr; r < r_end; ++r) {
                int base = r * cols;
                for (int c = tc + 1; c < c_end; ++c) {
                    int key = output[base + c];
                    int j = c - 1;
                    while (j >= tc && output[base + j] < key) {
                        output[base + j + 1] = output[base + j];
                        --j;
                    }
                    output[base + j + 1] = key;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_block_rank(const int *input, int *output, int rows, int cols, int tile_h, int tile_w)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    const int rows_m1 = rows - 1;
    const int cols_m1 = cols - 1;

    for (int tr = 0; tr < rows; tr += tile_h) {
        int r_end = tr + tile_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int tc = 0; tc < cols; tc += tile_w) {
            int c_end = tc + tile_w;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = tr; r < r_end; ++r) {
                int out_base = r * cols;
                int vec_start = tc;
                int vec_end = tc;

                if (r > 0 && r < rows_m1) {
                    if (vec_start < 1) {
                        vec_start = 1;
                    }
                    vec_end = c_end;
                    if (vec_end > cols_m1) {
                        vec_end = cols_m1;
                    }
                    if (vec_end < vec_start) {
                        vec_end = vec_start;
                    }
                }

                for (int c = tc; c < vec_start; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        int row_base = rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[row_base + cc];
                        }
                    }
                    output[out_base + c] = sum;
                }

                if (r > 0 && r < rows_m1 && vec_start < vec_end) {
                    const int32_t *row_m1 = (const int32_t *)(input + (r - 1) * cols);
                    const int32_t *row_0 = (const int32_t *)(input + r * cols);
                    const int32_t *row_p1 = (const int32_t *)(input + (r + 1) * cols);
                    int32_t *out_row = (int32_t *)(output + out_base);

                    int c = vec_start;
                    while (c < vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - c));

                        vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                        vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                        vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);

                        vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                        vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
                        vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);

                        vint32m1_t d0 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                        vint32m1_t d1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                        vint32m1_t d2 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, d0, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, d1, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, d2, vl);

                        __riscv_vse32_v_i32m1(out_row + c, sum, vl);
                        c += (int)vl;
                    }
                }

                for (int c = vec_end; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        int row_base = rr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[row_base + cc];
                        }
                    }
                    output[out_base + c] = sum;
                }
            }

            for (int r = tr; r < r_end; ++r) {
                int base = r * cols;
                for (int c = tc + 1; c < c_end; ++c) {
                    int key = output[base + c];
                    int j = c - 1;
                    while (j >= tc && output[base + j] < key) {
                        output[base + j + 1] = output[base + j];
                        --j;
                    }
                    output[base + j + 1] = key;
                }
            }
        }
    }
}
