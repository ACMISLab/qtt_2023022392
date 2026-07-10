/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2677
 * Dataset record id: teacher::codenet_627bb3fe6567817e_variant_b::grounded_direct_v1
 * sample_id: codenet_627bb3fe6567817e_variant_b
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
int parse_matrix_and_boxsum3x3(const char *text, int rows, int cols, int *matrix, int *boxsum) {
    if (!text || !matrix || !boxsum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int parsed = 0;
    const char *p = text;

    for (; parsed < total;) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        for (;;) {
            char ch = *p;
            if (ch == '\0') {
                break;
            }
            if (ch == '-') {
                sign = -1;
                ++p;
                break;
            }
            if (ch >= '0' && ch <= '9') {
                value = ch - '0';
                has_digit = 1;
                ++p;
                break;
            }
            ++p;
        }

        for (; *p >= '0' && *p <= '9'; ++p) {
            value = value * 10 + (*p - '0');
            has_digit = 1;
        }

        if (has_digit) {
            matrix[parsed] = sign * value;
            ++parsed;
        } else if (*p == '\0') {
            break;
        }
    }

    for (int i = parsed; i < total; ++i) {
        matrix[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                }
            }
            boxsum[r * cols + c] = sum;
        }
    }

    return parsed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_matrix_and_boxsum3x3(const char *text, int rows, int cols, int *matrix, int *boxsum)
{
    if (!text || !matrix || !boxsum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int parsed = 0;
    const char *p = text;

    while (parsed < total) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        for (;;) {
            char ch = *p;
            if (ch == '\0') {
                break;
            }
            if (ch == '-') {
                sign = -1;
                ++p;
                break;
            }
            if (ch >= '0' && ch <= '9') {
                value = ch - '0';
                has_digit = 1;
                ++p;
                break;
            }
            ++p;
        }

        while (*p >= '0' && *p <= '9') {
            value = value * 10 + (*p - '0');
            has_digit = 1;
            ++p;
        }

        if (has_digit) {
            matrix[parsed] = sign * value;
            ++parsed;
        } else if (*p == '\0') {
            break;
        }
    }

    {
        int i = parsed;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(matrix + i), vz, vl);
            i += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *row_ptr = matrix + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += row_ptr[cc];
                    }
                }
                boxsum[r * cols + c] = sum;
            }
        }
        return parsed;
    }

    for (int c = 0; c < cols; ++c) {
        int sum = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const int *row_ptr = matrix + rr * cols;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum += row_ptr[cc];
            }
        }
        boxsum[c] = sum;
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                }
            }
            boxsum[r * cols + c] = sum;
        }

        const int32_t *row_m1 = (const int32_t *)(matrix + (r - 1) * cols);
        const int32_t *row_0 = (const int32_t *)(matrix + r * cols);
        const int32_t *row_p1 = (const int32_t *)(matrix + (r + 1) * cols);
        int32_t *out = (int32_t *)(boxsum + r * cols);

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 + c - 1, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + c + 1, vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 + c - 1, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + c + 1, vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1(row_p1 + c - 1, vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1(row_p1 + c + 1, vl);

            vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vl);
            s = __riscv_vadd_vv_i32m1(s, a2, vl);
            s = __riscv_vadd_vv_i32m1(s, b0, vl);
            s = __riscv_vadd_vv_i32m1(s, b1, vl);
            s = __riscv_vadd_vv_i32m1(s, b2, vl);
            s = __riscv_vadd_vv_i32m1(s, d0, vl);
            s = __riscv_vadd_vv_i32m1(s, d1, vl);
            s = __riscv_vadd_vv_i32m1(s, d2, vl);

            __riscv_vse32_v_i32m1(out + c, s, vl);
            c += (int)vl;
        }

        {
            int cc = cols - 1;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int c2 = cc + dc;
                    if (c2 < 0 || c2 >= cols) {
                        continue;
                    }
                    sum += row_ptr[c2];
                }
            }
            boxsum[r * cols + cc] = sum;
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = matrix + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += row_ptr[cc];
                }
            }
            boxsum[r * cols + c] = sum;
        }
    }

    return parsed;
}
