/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6977
 * Dataset record id: teacher::codenet_9ad43882d6c4dc03_variant_b::grounded_direct_v1
 * sample_id: codenet_9ad43882d6c4dc03_variant_b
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
int block_neighborhood_sum(const int *input, int *output, int rows, int cols, int block_rows, int block_cols)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return -1;
    }

    int block_r = 0;
    while (block_r < rows) {
        int block_c = 0;
        while (block_c < cols) {
            int r_end = block_r + block_rows;
            if (r_end > rows) {
                r_end = rows;
            }

            int c_end = block_c + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int pending_index[128];
            int pending_value[128];
            int top = 0;

            int r = block_r;
            while (r < r_end) {
                int c = block_c;
                while (c < c_end) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    int rr = r0;
                    while (rr <= r1) {
                        int cc = c0;
                        while (cc <= c1) {
                            sum += input[rr * cols + cc];
                            cc++;
                        }
                        rr++;
                    }

                    pending_index[top] = r * cols + c;
                    pending_value[top] = sum;
                    top++;

                    if (top == 128) {
                        while (top > 0) {
                            top--;
                            output[pending_index[top]] = pending_value[top];
                        }
                    }

                    c++;
                }
                r++;
            }

            while (top > 0) {
                top--;
                output[pending_index[top]] = pending_value[top];
            }

            block_c += block_cols;
        }
        block_r += block_rows;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_sum(const int *input, int *output, int rows, int cols, int block_rows, int block_cols)
{
    if (input == 0 || output == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return -1;
    }

    if (input == output) {
        int block_r = 0;
        while (block_r < rows) {
            int block_c = 0;
            while (block_c < cols) {
                int r_end = block_r + block_rows;
                if (r_end > rows) {
                    r_end = rows;
                }

                int c_end = block_c + block_cols;
                if (c_end > cols) {
                    c_end = cols;
                }

                int pending_index[128];
                int pending_value[128];
                int top = 0;

                int r = block_r;
                while (r < r_end) {
                    int c = block_c;
                    while (c < c_end) {
                        int r0 = (r > 0) ? (r - 1) : r;
                        int r1 = (r + 1 < rows) ? (r + 1) : r;
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;

                        int sum = 0;
                        int rr = r0;
                        while (rr <= r1) {
                            int cc = c0;
                            while (cc <= c1) {
                                sum += input[rr * cols + cc];
                                cc++;
                            }
                            rr++;
                        }

                        pending_index[top] = r * cols + c;
                        pending_value[top] = sum;
                        top++;

                        if (top == 128) {
                            while (top > 0) {
                                top--;
                                output[pending_index[top]] = pending_value[top];
                            }
                        }

                        c++;
                    }
                    r++;
                }

                while (top > 0) {
                    top--;
                    output[pending_index[top]] = pending_value[top];
                }

                block_c += block_cols;
            }
            block_r += block_rows;
        }

        return 0;
    }

    const int32_t *in32 = (const int32_t *)input;
    int32_t *out32 = (int32_t *)output;

    int block_r = 0;
    while (block_r < rows) {
        int block_c = 0;
        while (block_c < cols) {
            int r_end = block_r + block_rows;
            if (r_end > rows) {
                r_end = rows;
            }

            int c_end = block_c + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = block_r;
            while (r < r_end) {
                int c = block_c;

                int interior_start = block_c;
                if (interior_start < 1) {
                    interior_start = 1;
                }
                int interior_end = c_end;
                if (interior_end > cols - 1) {
                    interior_end = cols - 1;
                }

                if (r > 0 && r < rows - 1 && interior_start < interior_end) {
                    while (c < interior_start) {
                        int r0 = (r > 0) ? (r - 1) : r;
                        int r1 = (r + 1 < rows) ? (r + 1) : r;
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;

                        int sum = 0;
                        int rr = r0;
                        while (rr <= r1) {
                            int cc = c0;
                            while (cc <= c1) {
                                sum += input[rr * cols + cc];
                                cc++;
                            }
                            rr++;
                        }

                        output[r * cols + c] = sum;
                        c++;
                    }

                    const int row_up = (r - 1) * cols;
                    const int row_mid = r * cols;
                    const int row_dn = (r + 1) * cols;

                    while (c < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                        vint32m1_t u_l = __riscv_vle32_v_i32m1(in32 + row_up + c - 1, vl);
                        vint32m1_t u_m = __riscv_vle32_v_i32m1(in32 + row_up + c, vl);
                        vint32m1_t u_r = __riscv_vle32_v_i32m1(in32 + row_up + c + 1, vl);

                        vint32m1_t m_l = __riscv_vle32_v_i32m1(in32 + row_mid + c - 1, vl);
                        vint32m1_t m_m = __riscv_vle32_v_i32m1(in32 + row_mid + c, vl);
                        vint32m1_t m_r = __riscv_vle32_v_i32m1(in32 + row_mid + c + 1, vl);

                        vint32m1_t d_l = __riscv_vle32_v_i32m1(in32 + row_dn + c - 1, vl);
                        vint32m1_t d_m = __riscv_vle32_v_i32m1(in32 + row_dn + c, vl);
                        vint32m1_t d_r = __riscv_vle32_v_i32m1(in32 + row_dn + c + 1, vl);

                        vint32m1_t sum = __riscv_vadd_vv_i32m1(u_l, u_m, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, u_r, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, m_l, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, m_m, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, m_r, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, d_l, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, d_m, vl);
                        sum = __riscv_vadd_vv_i32m1(sum, d_r, vl);

                        __riscv_vse32_v_i32m1(out32 + row_mid + c, sum, vl);
                        c += (int)vl;
                    }
                }

                while (c < c_end) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    int rr = r0;
                    while (rr <= r1) {
                        int cc = c0;
                        while (cc <= c1) {
                            sum += input[rr * cols + cc];
                            cc++;
                        }
                        rr++;
                    }

                    output[r * cols + c] = sum;
                    c++;
                }

                r++;
            }

            block_c += block_cols;
        }
        block_r += block_rows;
    }

    return 0;
}
