/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5262
 * Dataset record id: teacher::codenet_d0fa7d7e26ecca03_variant_b::grounded_direct_v1
 * sample_id: codenet_d0fa7d7e26ecca03_variant_b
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
void build_fixed6_matrix_with_neighborhood(const char *text, int rows, int cols, int cell_stride, int *fixed6, long long *neighbor_sum) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            const char *s = text + (r * cols + c) * cell_stride;
            int p = 0;
            int sign = 1;

            if (s[p] == '-') {
                sign = -1;
                p++;
            } else if (s[p] == '+') {
                p++;
            }

            int int_part = 0;
            while (s[p] != '\0' && s[p] != '.') {
                char ch = s[p];
                if (ch >= '0' && ch <= '9') {
                    int_part = int_part * 10 + (ch - '0');
                }
                p++;
            }

            if (s[p] == '.') {
                p++;
            }

            int frac_part = 0;
            int frac_digits = 0;
            while (s[p] != '\0' && frac_digits < 6) {
                char ch = s[p];
                if (ch >= '0' && ch <= '9') {
                    frac_part = frac_part * 10 + (ch - '0');
                    frac_digits++;
                }
                p++;
            }

            while (frac_digits < 6) {
                frac_part *= 10;
                frac_digits++;
            }

            fixed6[r * cols + c] = sign * (int_part * 1000000 + frac_part);
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            long long acc = 0;
            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    acc += (long long)fixed6[rr * cols + cc];
                    cc++;
                }
                rr++;
            }

            neighbor_sum[r * cols + c] = acc;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_fixed6_matrix_with_neighborhood(const char *text, int rows, int cols, int cell_stride, int *fixed6, long long *neighbor_sum)
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            const char *s = text + (r * cols + c) * cell_stride;
            int p = 0;
            int sign = 1;

            if (s[p] == '-') {
                sign = -1;
                p++;
            } else if (s[p] == '+') {
                p++;
            }

            int int_part = 0;
            while (s[p] != '\0' && s[p] != '.') {
                char ch = s[p];
                if (ch >= '0' && ch <= '9') {
                    int_part = int_part * 10 + (ch - '0');
                }
                p++;
            }

            if (s[p] == '.') {
                p++;
            }

            int frac_part = 0;
            int frac_digits = 0;
            while (s[p] != '\0' && frac_digits < 6) {
                char ch = s[p];
                if (ch >= '0' && ch <= '9') {
                    frac_part = frac_part * 10 + (ch - '0');
                    frac_digits++;
                }
                p++;
            }

            while (frac_digits < 6) {
                frac_part *= 10;
                frac_digits++;
            }

            fixed6[r * cols + c] = sign * (int_part * 1000000 + frac_part);
            c++;
        }
        r++;
    }

    if (rows <= 0 || cols <= 0) {
        return;
    }

    int64_t *neighbor64 = (int64_t *)neighbor_sum;
    int64_t top_row[cols];
    int64_t mid_row[cols];
    int64_t bot_row[cols];

    if (rows == 1) {
        int c = 0;
        while (c < cols) {
            mid_row[c] = (int64_t)fixed6[c];
            c++;
        }

        if (cols == 1) {
            neighbor64[0] = mid_row[0];
        } else {
            neighbor64[0] = mid_row[0] + mid_row[1];
            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));
                vint64m1_t vlft = __riscv_vle64_v_i64m1(mid_row + c - 1, vl);
                vint64m1_t vctr = __riscv_vle64_v_i64m1(mid_row + c, vl);
                vint64m1_t vrgt = __riscv_vle64_v_i64m1(mid_row + c + 1, vl);
                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vlft, vctr, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, vrgt, vl);
                __riscv_vse64_v_i64m1(neighbor64 + c, vsum, vl);
                c += (int)vl;
            }
            neighbor64[cols - 1] = mid_row[cols - 2] + mid_row[cols - 1];
        }
        return;
    }

    {
        int c = 0;
        while (c < cols) {
            mid_row[c] = (int64_t)fixed6[c];
            bot_row[c] = (int64_t)fixed6[cols + c];
            c++;
        }

        if (cols == 1) {
            neighbor64[0] = mid_row[0] + bot_row[0];
        } else {
            neighbor64[0] = mid_row[0] + mid_row[1] + bot_row[0] + bot_row[1];
            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));
                vint64m1_t m0 = __riscv_vle64_v_i64m1(mid_row + c - 1, vl);
                vint64m1_t m1 = __riscv_vle64_v_i64m1(mid_row + c, vl);
                vint64m1_t m2 = __riscv_vle64_v_i64m1(mid_row + c + 1, vl);
                vint64m1_t b0 = __riscv_vle64_v_i64m1(bot_row + c - 1, vl);
                vint64m1_t b1 = __riscv_vle64_v_i64m1(bot_row + c, vl);
                vint64m1_t b2 = __riscv_vle64_v_i64m1(bot_row + c + 1, vl);

                vint64m1_t vsum = __riscv_vadd_vv_i64m1(m0, m1, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, m2, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, b0, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, b1, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, b2, vl);

                __riscv_vse64_v_i64m1(neighbor64 + c, vsum, vl);
                c += (int)vl;
            }
            neighbor64[cols - 1] = mid_row[cols - 2] + mid_row[cols - 1] + bot_row[cols - 2] + bot_row[cols - 1];
        }
    }

    r = 1;
    while (r < rows - 1) {
        const int *src_top = fixed6 + (r - 1) * cols;
        const int *src_mid = fixed6 + r * cols;
        const int *src_bot = fixed6 + (r + 1) * cols;

        int c = 0;
        while (c < cols) {
            top_row[c] = (int64_t)src_top[c];
            mid_row[c] = (int64_t)src_mid[c];
            bot_row[c] = (int64_t)src_bot[c];
            c++;
        }

        size_t base = (size_t)r * (size_t)cols;
        if (cols == 1) {
            neighbor64[base] = top_row[0] + mid_row[0] + bot_row[0];
        } else {
            neighbor64[base] = top_row[0] + top_row[1] + mid_row[0] + mid_row[1] + bot_row[0] + bot_row[1];
            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));
                vint64m1_t t0 = __riscv_vle64_v_i64m1(top_row + c - 1, vl);
                vint64m1_t t1 = __riscv_vle64_v_i64m1(top_row + c, vl);
                vint64m1_t t2 = __riscv_vle64_v_i64m1(top_row + c + 1, vl);
                vint64m1_t m0 = __riscv_vle64_v_i64m1(mid_row + c - 1, vl);
                vint64m1_t m1 = __riscv_vle64_v_i64m1(mid_row + c, vl);
                vint64m1_t m2 = __riscv_vle64_v_i64m1(mid_row + c + 1, vl);
                vint64m1_t b0 = __riscv_vle64_v_i64m1(bot_row + c - 1, vl);
                vint64m1_t b1 = __riscv_vle64_v_i64m1(bot_row + c, vl);
                vint64m1_t b2 = __riscv_vle64_v_i64m1(bot_row + c + 1, vl);

                vint64m1_t vsum = __riscv_vadd_vv_i64m1(t0, t1, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, t2, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, m0, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, m1, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, m2, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, b0, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, b1, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, b2, vl);

                __riscv_vse64_v_i64m1(neighbor64 + base + (size_t)c, vsum, vl);
                c += (int)vl;
            }
            neighbor64[base + (size_t)(cols - 1)] =
                top_row[cols - 2] + top_row[cols - 1] +
                mid_row[cols - 2] + mid_row[cols - 1] +
                bot_row[cols - 2] + bot_row[cols - 1];
        }

        r++;
    }

    {
        const int *src_top = fixed6 + (rows - 2) * cols;
        const int *src_mid = fixed6 + (rows - 1) * cols;
        int c = 0;
        while (c < cols) {
            top_row[c] = (int64_t)src_top[c];
            mid_row[c] = (int64_t)src_mid[c];
            c++;
        }

        size_t base = (size_t)(rows - 1) * (size_t)cols;
        if (cols == 1) {
            neighbor64[base] = top_row[0] + mid_row[0];
        } else {
            neighbor64[base] = top_row[0] + top_row[1] + mid_row[0] + mid_row[1];
            c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - 1 - c));
                vint64m1_t t0 = __riscv_vle64_v_i64m1(top_row + c - 1, vl);
                vint64m1_t t1 = __riscv_vle64_v_i64m1(top_row + c, vl);
                vint64m1_t t2 = __riscv_vle64_v_i64m1(top_row + c + 1, vl);
                vint64m1_t m0 = __riscv_vle64_v_i64m1(mid_row + c - 1, vl);
                vint64m1_t m1 = __riscv_vle64_v_i64m1(mid_row + c, vl);
                vint64m1_t m2 = __riscv_vle64_v_i64m1(mid_row + c + 1, vl);

                vint64m1_t vsum = __riscv_vadd_vv_i64m1(t0, t1, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, t2, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, m0, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, m1, vl);
                vsum = __riscv_vadd_vv_i64m1(vsum, m2, vl);

                __riscv_vse64_v_i64m1(neighbor64 + base + (size_t)c, vsum, vl);
                c += (int)vl;
            }
            neighbor64[base + (size_t)(cols - 1)] =
                top_row[cols - 2] + top_row[cols - 1] +
                mid_row[cols - 2] + mid_row[cols - 1];
        }
    }
}
