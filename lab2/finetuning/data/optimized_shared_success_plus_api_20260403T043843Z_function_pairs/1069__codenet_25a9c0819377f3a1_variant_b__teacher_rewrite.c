/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1069
 * Dataset record id: teacher::codenet_25a9c0819377f3a1_variant_b::grounded_direct_v1
 * sample_id: codenet_25a9c0819377f3a1_variant_b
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
void parse_decimal_grid_neighbor_sum(const char **cells, int rows, int cols, int cell_stride, int matrix_stride, int *parsed, int *neighbor_sum) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            const char *s = cells[r * cell_stride + c];
            if (s == 0) {
                parsed[r * matrix_stride + c] = 0;
                c++;
                continue;
            }

            int sign = 1;
            if (s[0] == '-') {
                sign = -1;
                s++;
            } else if (s[0] == '+') {
                s++;
            }

            long long int_part = 0;
            int p = 0;
            while (s[p] != '\0' && s[p] != '.') {
                char ch = s[p];
                if (ch < '0' || ch > '9') {
                    break;
                }
                int_part = int_part * 10 + (long long)(ch - '0');
                p++;
            }

            long long frac_part = 0;
            int frac_digits = 0;
            if (s[p] == '.') {
                p++;
                while (s[p] != '\0' && frac_digits < 6) {
                    char ch = s[p];
                    if (ch < '0' || ch > '9') {
                        break;
                    }
                    frac_part = frac_part * 10 + (long long)(ch - '0');
                    frac_digits++;
                    p++;
                }
            }

            while (frac_digits < 6) {
                frac_part *= 10;
                frac_digits++;
            }

            {
                long long scaled = int_part * 1000000LL + frac_part;
                if (sign < 0) {
                    scaled = -scaled;
                }
                parsed[r * matrix_stride + c] = (int)scaled;
            }

            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c_block = 0;
        while (c_block < cols) {
            int c = c_block;
            int c_limit = c_block + 2;
            if (c_limit > cols) {
                c_limit = cols;
            }

            while (c < c_limit) {
                long long acc = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (cc >= 0 && cc < cols) {
                                acc += (long long)parsed[rr * matrix_stride + cc];
                            }
                            cc++;
                        }
                    }
                    rr++;
                }
                neighbor_sum[r * matrix_stride + c] = (int)acc;
                c++;
            }

            c_block += 2;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void parse_decimal_grid_neighbor_sum(const char **cells, int rows, int cols, int cell_stride, int matrix_stride, int *parsed, int *neighbor_sum)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            const char *s = cells[r * cell_stride + c];
            if (s == 0) {
                parsed[r * matrix_stride + c] = 0;
                c++;
                continue;
            }

            int sign = 1;
            if (s[0] == '-') {
                sign = -1;
                s++;
            } else if (s[0] == '+') {
                s++;
            }

            long long int_part = 0;
            int p = 0;
            while (s[p] != '\0' && s[p] != '.') {
                char ch = s[p];
                if (ch < '0' || ch > '9') {
                    break;
                }
                int_part = int_part * 10 + (long long)(ch - '0');
                p++;
            }

            long long frac_part = 0;
            int frac_digits = 0;
            if (s[p] == '.') {
                p++;
                while (s[p] != '\0' && frac_digits < 6) {
                    char ch = s[p];
                    if (ch < '0' || ch > '9') {
                        break;
                    }
                    frac_part = frac_part * 10 + (long long)(ch - '0');
                    frac_digits++;
                    p++;
                }
            }

            while (frac_digits < 6) {
                frac_part *= 10;
                frac_digits++;
            }

            {
                long long scaled = int_part * 1000000LL + frac_part;
                if (sign < 0) {
                    scaled = -scaled;
                }
                parsed[r * matrix_stride + c] = (int)scaled;
            }

            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int *out_row = neighbor_sum + r * matrix_stride;

        if (cols <= 0) {
            r++;
            continue;
        }

        if (rows < 3 || cols < 3 || r == 0 || r == rows - 1) {
            int c = 0;
            while (c < cols) {
                long long acc = 0;
                int rr = r - 1;
                while (rr <= r + 1) {
                    if (rr >= 0 && rr < rows) {
                        int cc = c - 1;
                        while (cc <= c + 1) {
                            if (cc >= 0 && cc < cols) {
                                acc += (long long)parsed[rr * matrix_stride + cc];
                            }
                            cc++;
                        }
                    }
                    rr++;
                }
                out_row[c] = (int)acc;
                c++;
            }
            r++;
            continue;
        }

        {
            int c = 0;
            long long acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            acc += (long long)parsed[rr * matrix_stride + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            out_row[c] = (int)acc;
        }

        {
            const int *up = parsed + (r - 1) * matrix_stride;
            const int *mid = parsed + r * matrix_stride;
            const int *down = parsed + (r + 1) * matrix_stride;
            int c = 1;
            int interior_end = cols - 1;

            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + c - 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + c, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + c + 1, vl), vl);

                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + c - 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + c, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + c + 1, vl), vl);

                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + c - 1, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + c, vl), vl);
                sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + c + 1, vl), vl);

                __riscv_vse32_v_i32m1(out_row + c, sum, vl);
                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            long long acc = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            acc += (long long)parsed[rr * matrix_stride + cc];
                        }
                        cc++;
                    }
                }
                rr++;
            }
            out_row[c] = (int)acc;
        }

        r++;
    }
}
