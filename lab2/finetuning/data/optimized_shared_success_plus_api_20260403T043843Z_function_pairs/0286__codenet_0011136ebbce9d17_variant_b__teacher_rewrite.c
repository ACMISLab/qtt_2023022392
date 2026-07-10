/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0286
 * Dataset record id: teacher::codenet_0011136ebbce9d17_variant_b::grounded_direct_v1
 * sample_id: codenet_0011136ebbce9d17_variant_b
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
void blocked_neighbor_accumulate(const int *input, int *output, int rows, int cols, int block_size)
{
    int br, bc, r, c, dr, dc;

    if (rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int sum = 0;
                    int count = 0;

                    for (dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[rr * cols + cc];
                            ++count;
                        }
                    }

                    output[r * cols + c] = sum / count;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_neighbor_accumulate(const int *input, int *output, int rows, int cols, int block_size)
{
    int br, bc, r, c, dr, dc;

    if (rows <= 0 || cols <= 0 || block_size <= 0) {
        return;
    }

    for (br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                int interior_row = (r > 0 && r + 1 < rows);
                int c_vec_start = bc;
                int c_vec_end = bc;

                if (interior_row) {
                    if (c_vec_start < 1) {
                        c_vec_start = 1;
                    }
                    c_vec_end = c_end;
                    if (c_vec_end > cols - 1) {
                        c_vec_end = cols - 1;
                    }
                }

                for (c = bc; c < (interior_row ? c_vec_start : c_end); ++c) {
                    int sum = 0;
                    int count = 0;

                    for (dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[rr * cols + cc];
                            ++count;
                        }
                    }

                    output[r * cols + c] = sum / count;
                }

                if (interior_row && c_vec_start < c_vec_end) {
                    const int *row_m1 = input + (r - 1) * cols;
                    const int *row_0 = input + r * cols;
                    const int *row_p1 = input + (r + 1) * cols;
                    int out_base = r * cols;

                    c = c_vec_start;
                    while (c < c_vec_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_vec_end - c));
                        vint32m1_t sumv = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
                        vint32m1_t tmpv = __riscv_vle32_v_i32m1(row_m1 + c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);
                        tmpv = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);

                        tmpv = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);
                        tmpv = __riscv_vle32_v_i32m1(row_0 + c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);
                        tmpv = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);

                        tmpv = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);
                        tmpv = __riscv_vle32_v_i32m1(row_p1 + c, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);
                        tmpv = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, tmpv, vl);

                        sumv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
                        __riscv_vse32_v_i32m1(output + out_base + c, sumv, vl);

                        c += (int)vl;
                    }
                }

                for (; c < c_end; ++c) {
                    int sum = 0;
                    int count = 0;

                    for (dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        for (dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += input[rr * cols + cc];
                            ++count;
                        }
                    }

                    output[r * cols + c] = sum / count;
                }
            }
        }
    }
}
