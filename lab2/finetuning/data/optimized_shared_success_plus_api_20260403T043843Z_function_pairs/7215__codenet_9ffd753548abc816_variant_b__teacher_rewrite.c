/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7215
 * Dataset record id: teacher::codenet_9ffd753548abc816_variant_b::spill_safe_v1
 * sample_id: codenet_9ffd753548abc816_variant_b
 * split: val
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
void parse_text_to_matrix_neighbor_accumulate(const char *text, int rows, int cols,
                                              int matrix_stride, int result_stride,
                                              int *matrix, int *result) {
    int p = 0;

    if (!text || !matrix || !result || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sign = 1;
            int value = 0;
            int has_digit = 0;

            while (text[p] != '\0' && (text[p] < '0' || text[p] > '9')) {
                if (text[p] == '-') {
                    sign = -sign;
                }
                ++p;
            }

            while (text[p] >= '0' && text[p] <= '9') {
                value = value * 10 + (text[p] - '0');
                has_digit = 1;
                ++p;
            }

            matrix[r * matrix_stride + c] = has_digit ? sign * value : 0;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int acc = 0;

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
                            acc += matrix[rr * matrix_stride + cc];
                        }
                    }

                    result[r * result_stride + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void parse_text_to_matrix_neighbor_accumulate(const char *text, int rows, int cols,
                                              int matrix_stride, int result_stride,
                                              int *matrix, int *result)
{
    int p = 0;

    if (!text || !matrix || !result || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sign = 1;
            int value = 0;
            int has_digit = 0;

            while (text[p] != '\0' && (text[p] < '0' || text[p] > '9')) {
                if (text[p] == '-') {
                    sign = -sign;
                }
                ++p;
            }

            while (text[p] >= '0' && text[p] <= '9') {
                value = value * 10 + (text[p] - '0');
                has_digit = 1;
                ++p;
            }

            matrix[r * matrix_stride + c] = has_digit ? (sign * value) : 0;
        }
    }

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                    if (r > 0 && r + 1 < rows && c > 0 && c + (int)vl <= cols - 1) {
                        const int32_t *row_m1 = (const int32_t *)(matrix + (r - 1) * matrix_stride);
                        const int32_t *row_0 = (const int32_t *)(matrix + r * matrix_stride);
                        const int32_t *row_p1 = (const int32_t *)(matrix + (r + 1) * matrix_stride);

                        vint32m1_t s = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_m1 + c, vl), vl);
                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl), vl);

                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_0 + (c - 1), vl), vl);
                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_0 + c, vl), vl);
                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_0 + (c + 1), vl), vl);

                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl), vl);
                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_p1 + c, vl), vl);
                        s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl), vl);

                        __riscv_vse32_v_i32m1((int32_t *)(result + r * result_stride + c), s, vl);
                        c += (int)vl;
                    } else {
                        int acc = 0;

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
                                acc += matrix[rr * matrix_stride + cc];
                            }
                        }

                        result[r * result_stride + c] = acc;
                        ++c;
                    }
                }
            }
        }
    }
}
