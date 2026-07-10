/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4773
 * Dataset record id: teacher::codenet_b98ea92f5c2b75ba_variant_b::grounded_direct_v1
 * sample_id: codenet_b98ea92f5c2b75ba_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
void block_neighbor_sum(const int *matrix, int *out, int rows, int cols, int block_h, int block_w) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }
    for (int br = 0; br < rows; br += block_h) {
        int br_end = br + block_h;
        if (br_end > rows) {
            br_end = rows;
        }
        for (int bc = 0; bc < cols; bc += block_w) {
            int bc_end = bc + block_w;
            if (bc_end > cols) {
                bc_end = cols;
            }
            for (int r = br; r < br_end; ++r) {
                for (int c = bc; c < bc_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += *(matrix + rr * cols + cc);
                        }
                    }
                    out[r * cols + c] = sum;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighbor_sum(const int *matrix, int *out, int rows, int cols, int block_h, int block_w)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    const int rows_m1 = rows - 1;
    const int cols_m1 = cols - 1;

    for (int br = 0; br < rows; br += block_h) {
        int br_end = br + block_h;
        if (br_end > rows) br_end = rows;

        for (int bc = 0; bc < cols; bc += block_w) {
            int bc_end = bc + block_w;
            if (bc_end > cols) bc_end = cols;

            for (int r = br; r < br_end; ++r) {
                const int out_row_off = r * cols;
                if (r > 0 && r < rows_m1) {
                    int interior_start = bc > 1 ? bc : 1;
                    int interior_end = bc_end < cols_m1 ? bc_end : cols_m1;

                    for (int c = bc; c < interior_start; ++c) {
                        int sum = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += matrix[rr * cols + cc];
                            }
                        }
                        out[out_row_off + c] = sum;
                    }

                    int c = interior_start;
                    const int32_t *row0 = (const int32_t *)(matrix + (r - 1) * cols + (c - 1));
                    const int32_t *row1 = (const int32_t *)(matrix + r * cols + (c - 1));
                    const int32_t *row2 = (const int32_t *)(matrix + (r + 1) * cols + (c - 1));
                    int32_t *outp = (int32_t *)(out + out_row_off + c);
                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vint32m1_t s00 = __riscv_vle32_v_i32m1(row0, vl);
                        vint32m1_t s01 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                        vint32m1_t s02 = __riscv_vle32_v_i32m1(row0 + 2, vl);
                        vint32m1_t s10 = __riscv_vle32_v_i32m1(row1, vl);
                        vint32m1_t s11 = __riscv_vle32_v_i32m1(row1 + 1, vl);
                        vint32m1_t s12 = __riscv_vle32_v_i32m1(row1 + 2, vl);
                        vint32m1_t s20 = __riscv_vle32_v_i32m1(row2, vl);
                        vint32m1_t s21 = __riscv_vle32_v_i32m1(row2 + 1, vl);
                        vint32m1_t s22 = __riscv_vle32_v_i32m1(row2 + 2, vl);

                        vint32m1_t sumv = __riscv_vadd_vv_i32m1(s00, s01, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, s02, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, s10, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, s11, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, s12, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, s20, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, s21, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, s22, vl);

                        __riscv_vse32_v_i32m1(outp, sumv, vl);
                        c += (int)vl;
                        row0 += vl;
                        row1 += vl;
                        row2 += vl;
                        outp += vl;
                    }

                    for (int c2 = interior_end; c2 < bc_end; ++c2) {
                        int sum = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c2 + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += matrix[rr * cols + cc];
                            }
                        }
                        out[out_row_off + c2] = sum;
                    }
                } else {
                    for (int c = bc; c < bc_end; ++c) {
                        int sum = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) continue;
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = c + dc;
                                if (cc < 0 || cc >= cols) continue;
                                sum += matrix[rr * cols + cc];
                            }
                        }
                        out[out_row_off + c] = sum;
                    }
                }
            }
        }
    }
}
