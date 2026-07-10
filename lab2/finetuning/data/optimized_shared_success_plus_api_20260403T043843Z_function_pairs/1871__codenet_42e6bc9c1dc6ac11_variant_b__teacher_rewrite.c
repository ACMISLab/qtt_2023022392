/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1871
 * Dataset record id: teacher::codenet_42e6bc9c1dc6ac11_variant_b::grounded_direct_v1
 * sample_id: codenet_42e6bc9c1dc6ac11_variant_b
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
int parse_matrix_and_neighbor_sum(const char *str, int rows, int cols, int matrix[rows][cols], int neighbor_sum[rows][cols]) {
    int idx = 0;
    int r = 0;

    if (!str || !matrix || !neighbor_sum || rows <= 0 || cols <= 0) {
        return -1;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sign = 1;
            int has_digit = 0;
            long long value = 0;
            long long limit;

            while (str[idx] == ' ' || str[idx] == '\t' || str[idx] == '\n' || str[idx] == ',') {
                idx++;
            }

            if (str[idx] == '\0') {
                return -2;
            }

            if (str[idx] == '+' || str[idx] == '-') {
                if (str[idx] == '-') {
                    sign = -1;
                }
                idx++;
            }

            limit = (sign == 1) ? 2147483647LL : 2147483648LL;

            while (str[idx] >= '0' && str[idx] <= '9') {
                int digit = str[idx] - '0';
                has_digit = 1;
                if (value > (limit - digit) / 10) {
                    return -3;
                }
                value = value * 10 + digit;
                idx++;
            }

            if (!has_digit) {
                return -4;
            }

            matrix[r][c] = (int)(sign * value);
            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int rr = r - 1;
            int sum = 0;

            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                        sum += matrix[rr][cc];
                    }
                    cc++;
                }
                rr++;
            }

            neighbor_sum[r][c] = sum;
            c++;
        }
        r++;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_matrix_and_neighbor_sum(const char *str, int rows, int cols,
                                  int matrix[rows][cols],
                                  int neighbor_sum[rows][cols])
{
    int idx = 0;
    int r = 0;

    if (!str || !matrix || !neighbor_sum || rows <= 0 || cols <= 0) {
        return -1;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sign = 1;
            int has_digit = 0;
            long long value = 0;
            long long limit;

            while (str[idx] == ' ' || str[idx] == '\t' || str[idx] == '\n' ||
                   str[idx] == ',') {
                idx++;
            }

            if (str[idx] == '\0') {
                return -2;
            }

            if (str[idx] == '+' || str[idx] == '-') {
                if (str[idx] == '-') {
                    sign = -1;
                }
                idx++;
            }

            limit = (sign == 1) ? 2147483647LL : 2147483648LL;

            while (str[idx] >= '0' && str[idx] <= '9') {
                int digit = str[idx] - '0';
                has_digit = 1;
                if (value > (limit - digit) / 10) {
                    return -3;
                }
                value = value * 10 + digit;
                idx++;
            }

            if (!has_digit) {
                return -4;
            }

            matrix[r][c] = (int)(sign * value);
            c++;
        }
        r++;
    }

    if (rows <= 2 || cols <= 2) {
        r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int rr = r - 1;
                int sum = 0;

                while (rr <= r + 1) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += matrix[rr][cc];
                        }
                        cc++;
                    }
                    rr++;
                }

                neighbor_sum[r][c] = sum;
                c++;
            }
            r++;
        }
        return 0;
    }

    r = 0;
    while (r < cols) {
        int rr = -1;
        int sum = 0;
        while (rr <= 1) {
            int cc = r - 1;
            while (cc <= r + 1) {
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    sum += matrix[rr][cc];
                }
                cc++;
            }
            rr++;
        }
        neighbor_sum[0][r] = sum;
        r++;
    }

    r = 1;
    while (r < rows - 1) {
        int *out = neighbor_sum[r];
        int *rowm1 = matrix[r - 1];
        int *row0 = matrix[r];
        int *rowp1 = matrix[r + 1];

        out[0] =
            rowm1[0] + rowm1[1] + row0[0] + row0[1] + rowp1[0] + rowp1[1];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *top_base = rowm1 + c - 1;
            const int *mid_base = row0 + c - 1;
            const int *bot_base = rowp1 + c - 1;

            vint32m1_t sum = __riscv_vle32_v_i32m1(top_base, vl);
            sum = __riscv_vadd_vv_i32m1(
                sum, __riscv_vle32_v_i32m1(top_base + 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(
                sum, __riscv_vle32_v_i32m1(top_base + 2, vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid_base, vl),
                                       vl);
            sum = __riscv_vadd_vv_i32m1(
                sum, __riscv_vle32_v_i32m1(mid_base + 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(
                sum, __riscv_vle32_v_i32m1(mid_base + 2, vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(bot_base, vl),
                                       vl);
            sum = __riscv_vadd_vv_i32m1(
                sum, __riscv_vle32_v_i32m1(bot_base + 1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(
                sum, __riscv_vle32_v_i32m1(bot_base + 2, vl), vl);

            __riscv_vse32_v_i32m1(out + c, sum, vl);
            c += (int)vl;
        }

        out[cols - 1] = rowm1[cols - 2] + rowm1[cols - 1] + row0[cols - 2] +
                        row0[cols - 1] + rowp1[cols - 2] + rowp1[cols - 1];

        r++;
    }

    r = 0;
    while (r < cols) {
        int rr = (rows - 1) - 1;
        int sum = 0;
        while (rr <= rows - 1) {
            int cc = r - 1;
            while (cc <= r + 1) {
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    sum += matrix[rr][cc];
                }
                cc++;
            }
            rr++;
        }
        neighbor_sum[rows - 1][r] = sum;
        r++;
    }

    return 0;
}
