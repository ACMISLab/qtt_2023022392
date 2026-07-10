/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5350
 * Dataset record id: teacher::codenet_d4e9608139c7e14e_variant_b::grounded_direct_v1
 * sample_id: codenet_d4e9608139c7e14e_variant_b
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
void multiscale_block_smooth(const int *input, int *output, int rows, int cols, int max_radius, int *workspace)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            output[r * cols + c] = input[r * cols + c];
            c++;
        }
        r++;
    }

    int radius = 1;
    while (radius <= max_radius) {
        int tile_row = 0;
        while (tile_row < rows) {
            int tile_col = 0;
            int row_end = tile_row + radius;
            if (row_end > rows) {
                row_end = rows;
            }

            while (tile_col < cols) {
                int col_end = tile_col + radius;
                if (col_end > cols) {
                    col_end = cols;
                }

                r = tile_row;
                while (r < row_end) {
                    int c = tile_col;
                    while (c < col_end) {
                        int sum = output[r * cols + c];
                        int count = 1;
                        int rr = r - radius;
                        int cc;

                        if (rr >= 0) {
                            sum += output[rr * cols + c];
                            count++;
                        }
                        rr = r + radius;
                        if (rr < rows) {
                            sum += output[rr * cols + c];
                            count++;
                        }

                        cc = c - radius;
                        if (cc >= 0) {
                            sum += output[r * cols + cc];
                            count++;
                        }
                        cc = c + radius;
                        if (cc < cols) {
                            sum += output[r * cols + cc];
                            count++;
                        }

                        workspace[r * cols + c] = sum / count;
                        c++;
                    }
                    r++;
                }

                tile_col = col_end;
            }

            tile_row = row_end;
        }

        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                output[r * cols + c] = workspace[r * cols + c];
                c++;
            }
            r++;
        }

        radius *= 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void multiscale_block_smooth(const int *input, int *output, int rows, int cols, int max_radius, int *workspace)
{
    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(input + base + c), vl);
            __riscv_vse32_v_i32m1((int32_t *)(output + base + c), v, vl);
            c += (int)vl;
        }
        r++;
    }

    int radius = 1;
    while (radius <= max_radius) {
        int tile_row = 0;
        while (tile_row < rows) {
            int tile_col = 0;
            int row_end = tile_row + radius;
            if (row_end > rows) {
                row_end = rows;
            }

            while (tile_col < cols) {
                int col_end = tile_col + radius;
                if (col_end > cols) {
                    col_end = cols;
                }

                r = tile_row;
                while (r < row_end) {
                    int row_base = r * cols;
                    int has_up = (r - radius) >= 0;
                    int has_down = (r + radius) < rows;
                    int up_base = (r - radius) * cols;
                    int down_base = (r + radius) * cols;

                    int interior_start = radius;
                    if (interior_start < 0) {
                        interior_start = 0;
                    }
                    if (interior_start > cols) {
                        interior_start = cols;
                    }

                    int interior_end = cols - radius;
                    if (interior_end < 0) {
                        interior_end = 0;
                    }
                    if (interior_end > cols) {
                        interior_end = cols;
                    }

                    int vec_lo = tile_col;
                    if (vec_lo < interior_start) {
                        vec_lo = interior_start;
                    }
                    if (vec_lo > col_end) {
                        vec_lo = col_end;
                    }

                    int vec_hi = col_end;
                    if (vec_hi > interior_end) {
                        vec_hi = interior_end;
                    }
                    if (vec_hi < vec_lo) {
                        vec_hi = vec_lo;
                    }

                    int c = tile_col;
                    while (c < vec_lo) {
                        int sum = output[row_base + c];
                        int count = 1;
                        int rr = r - radius;

                        if (rr >= 0) {
                            sum += output[rr * cols + c];
                            count++;
                        }

                        rr = r + radius;
                        if (rr < rows) {
                            sum += output[rr * cols + c];
                            count++;
                        }

                        int cc = c - radius;
                        if (cc >= 0) {
                            sum += output[row_base + cc];
                            count++;
                        }

                        cc = c + radius;
                        if (cc < cols) {
                            sum += output[row_base + cc];
                            count++;
                        }

                        workspace[row_base + c] = sum / count;
                        c++;
                    }

                    if (vec_lo < vec_hi) {
                        int interior_count = 3 + has_up + has_down;
                        c = vec_lo;
                        while (c < vec_hi) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_hi - c));
                            vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)(output + row_base + c), vl);

                            if (has_up) {
                                vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(output + up_base + c), vl);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                            }

                            if (has_down) {
                                vint32m1_t vdown = __riscv_vle32_v_i32m1((const int32_t *)(output + down_base + c), vl);
                                vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                            }

                            vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(output + row_base + c - radius), vl);
                            vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(output + row_base + c + radius), vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                            vsum = __riscv_vdiv_vx_i32m1(vsum, interior_count, vl);
                            __riscv_vse32_v_i32m1((int32_t *)(workspace + row_base + c), vsum, vl);

                            c += (int)vl;
                        }
                    }

                    c = vec_hi;
                    while (c < col_end) {
                        int sum = output[row_base + c];
                        int count = 1;
                        int rr = r - radius;

                        if (rr >= 0) {
                            sum += output[rr * cols + c];
                            count++;
                        }

                        rr = r + radius;
                        if (rr < rows) {
                            sum += output[rr * cols + c];
                            count++;
                        }

                        int cc = c - radius;
                        if (cc >= 0) {
                            sum += output[row_base + cc];
                            count++;
                        }

                        cc = c + radius;
                        if (cc < cols) {
                            sum += output[row_base + cc];
                            count++;
                        }

                        workspace[row_base + c] = sum / count;
                        c++;
                    }

                    r++;
                }

                tile_col = col_end;
            }

            tile_row = row_end;
        }

        r = 0;
        while (r < rows) {
            int base = r * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(workspace + base + c), vl);
                __riscv_vse32_v_i32m1((int32_t *)(output + base + c), v, vl);
                c += (int)vl;
            }
            r++;
        }

        radius *= 2;
    }
}
