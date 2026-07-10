/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4887
 * Dataset record id: teacher::codenet_bf61ee65d24eba71_variant_b::grounded_direct_v1
 * sample_id: codenet_bf61ee65d24eba71_variant_b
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
void smooth_fixed_point_grid(const char *cells, int rows, int cols, int cell_width,
                             int in_row_stride, int frac_digits,
                             int *parsed, int parsed_stride,
                             int *out, int out_stride) {
    if (!cells || !parsed || !out || rows <= 0 || cols <= 0 || cell_width <= 0 ||
        in_row_stride <= 0 || parsed_stride < cols || out_stride < cols) {
        return;
    }

    if (frac_digits < 0) {
        frac_digits = 0;
    } else if (frac_digits > 9) {
        frac_digits = 9;
    }

    int scale = 1;
    for (int i = 0; i < frac_digits; ++i) {
        scale *= 10;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const char *p = cells + r * in_row_stride + c * cell_width;
            int sign = 1;
            int int_part = 0;
            int frac_part = 0;
            int frac_count = 0;
            int seen_dot = 0;

            for (int k = 0; k < cell_width; ++k) {
                char ch = p[k];
                if (ch == '\0') {
                    break;
                }
                if (k == 0 && ch == '-') {
                    sign = -1;
                    continue;
                }
                if (k == 0 && ch == '+') {
                    continue;
                }
                if (ch == '.') {
                    seen_dot = 1;
                    continue;
                }
                if (ch < '0' || ch > '9') {
                    continue;
                }

                int digit = ch - '0';
                if (!seen_dot) {
                    int_part = int_part * 10 + digit;
                } else if (frac_count < frac_digits) {
                    frac_part = frac_part * 10 + digit;
                    ++frac_count;
                }
            }

            while (frac_count < frac_digits) {
                frac_part *= 10;
                ++frac_count;
            }

            parsed[r * parsed_stride + c] = sign * (int_part * scale + frac_part);
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int count = 0;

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
                    sum += parsed[rr * parsed_stride + cc];
                    ++count;
                }
            }

            out[r * out_stride + c] = (count > 0) ? (sum / count) : 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_fixed_point_grid(const char *cells, int rows, int cols, int cell_width, int in_row_stride, int frac_digits, int *parsed, int parsed_stride, int *out, int out_stride)
{
    if (!cells || !parsed || !out || rows <= 0 || cols <= 0 || cell_width <= 0 ||
        in_row_stride <= 0 || parsed_stride < cols || out_stride < cols) {
        return;
    }

    if (frac_digits < 0) {
        frac_digits = 0;
    } else if (frac_digits > 9) {
        frac_digits = 9;
    }

    int scale = 1;
    for (int i = 0; i < frac_digits; ++i) {
        scale *= 10;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const char *p = cells + r * in_row_stride + c * cell_width;
            int sign = 1;
            int int_part = 0;
            int frac_part = 0;
            int frac_count = 0;
            int seen_dot = 0;

            for (int k = 0; k < cell_width; ++k) {
                char ch = p[k];
                if (ch == '\0') {
                    break;
                }
                if (k == 0 && ch == '-') {
                    sign = -1;
                    continue;
                }
                if (k == 0 && ch == '+') {
                    continue;
                }
                if (ch == '.') {
                    seen_dot = 1;
                    continue;
                }
                if (ch < '0' || ch > '9') {
                    continue;
                }

                int digit = ch - '0';
                if (!seen_dot) {
                    int_part = int_part * 10 + digit;
                } else if (frac_count < frac_digits) {
                    frac_part = frac_part * 10 + digit;
                    ++frac_count;
                }
            }

            while (frac_count < frac_digits) {
                frac_part *= 10;
                ++frac_count;
            }

            parsed[r * parsed_stride + c] = sign * (int_part * scale + frac_part);
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int count = 0;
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
                        sum += parsed[rr * parsed_stride + cc];
                        ++count;
                    }
                }
                out[r * out_stride + c] = (count > 0) ? (sum / count) : 0;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int sum0 = 0, cnt0 = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum0 += parsed[rr * parsed_stride + cc];
                ++cnt0;
            }
        }
        out[c] = (cnt0 > 0) ? (sum0 / cnt0) : 0;

        int sumb = 0, cntb = 0;
        int rb = rows - 1;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = rb + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sumb += parsed[rr * parsed_stride + cc];
                ++cntb;
            }
        }
        out[rb * out_stride + c] = (cntb > 0) ? (sumb / cntb) : 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int suml = 0, cntl = 0;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                suml += parsed[rr * parsed_stride + cc];
                ++cntl;
            }
        }
        out[r * out_stride] = (cntl > 0) ? (suml / cntl) : 0;

        int sumr = 0, cntr = 0;
        int c_last = cols - 1;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c_last + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sumr += parsed[rr * parsed_stride + cc];
                ++cntr;
            }
        }
        out[r * out_stride + c_last] = (cntr > 0) ? (sumr / cntr) : 0;

        const int *top = parsed + (r - 1) * parsed_stride;
        const int *mid = parsed + r * parsed_stride;
        const int *bot = parsed + (r + 1) * parsed_stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t sumv = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(top + c - 1), vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(top + c), vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(top + c + 1), vl);

            vint32m1_t v3 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
            vint32m1_t v4 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
            vint32m1_t v5 = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

            vint32m1_t v6 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c - 1), vl);
            vint32m1_t v7 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c), vl);
            vint32m1_t v8 = __riscv_vle32_v_i32m1((const int32_t *)(bot + c + 1), vl);

            sumv = __riscv_vadd_vv_i32m1(sumv, v0, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v1, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v2, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v3, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v4, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v5, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v6, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v7, vl);
            sumv = __riscv_vadd_vv_i32m1(sumv, v8, vl);
            vint32m1_t outv = __riscv_vdiv_vx_i32m1(sumv, 9, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out + r * out_stride + c), outv, vl);

            c += (int)vl;
        }
    }
}
