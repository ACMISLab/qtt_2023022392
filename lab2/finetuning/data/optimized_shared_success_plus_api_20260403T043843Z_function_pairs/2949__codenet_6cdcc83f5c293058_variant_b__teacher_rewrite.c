/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2949
 * Dataset record id: teacher::codenet_6cdcc83f5c293058_variant_b::grounded_direct_v1
 * sample_id: codenet_6cdcc83f5c293058_variant_b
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
int parse_grid_and_neighbor_sum(const char *str, int rows, int cols,
                                int grid[rows][cols], int neighbor_sum[rows][cols]) {
    int i = 0;
    int r = 0;

    if (str == 0 || grid == 0 || neighbor_sum == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sign = 1;
            int value = 0;
            int has_digit = 0;

            while (str[i] != '\0' &&
                   (str[i] == ' ' || (str[i] >= 9 && str[i] <= 13) || str[i] == ',' || str[i] == ';')) {
                i++;
            }

            if (str[i] == '-') {
                sign = -1;
                i++;
            } else if (str[i] == '+') {
                i++;
            }

            while (str[i] >= '0' && str[i] <= '9') {
                value = value * 10 + (str[i] - '0');
                has_digit = 1;
                i++;
            }

            if (!has_digit) {
                return -2;
            }

            grid[r][c] = sign * value;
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
                        sum += grid[rr][cc];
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

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_grid_and_neighbor_sum(const char *str, int rows, int cols, int grid[rows][cols], int neighbor_sum[rows][cols])
{
    int i = 0;
    int r = 0;

    if (str == 0 || grid == 0 || neighbor_sum == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sign = 1;
            int value = 0;
            int has_digit = 0;

            while (str[i] != '\0' &&
                   (str[i] == ' ' || (str[i] >= 9 && str[i] <= 13) || str[i] == ',' || str[i] == ';')) {
                i++;
            }

            if (str[i] == '-') {
                sign = -1;
                i++;
            } else if (str[i] == '+') {
                i++;
            }

            while (str[i] >= '0' && str[i] <= '9') {
                value = value * 10 + (str[i] - '0');
                has_digit = 1;
                i++;
            }

            if (!has_digit) {
                return -2;
            }

            grid[r][c] = sign * value;
            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                int sum = 0;
                for (int rr = r - 1; rr <= r + 1; rr++) {
                    for (int cc = c - 1; cc <= c + 1; cc++) {
                        if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                            sum += grid[rr][cc];
                        }
                    }
                }
                neighbor_sum[r][c] = sum;
            }
        }
        return rows * cols;
    }

    for (int c = 0; c < cols; c++) {
        int sum_top = 0;
        for (int rr = 0; rr <= 1; rr++) {
            for (int cc = c - 1; cc <= c + 1; cc++) {
                if (cc >= 0 && cc < cols) {
                    sum_top += grid[rr][cc];
                }
            }
        }
        neighbor_sum[0][c] = sum_top;

        int sum_bottom = 0;
        for (int rr = rows - 2; rr <= rows - 1; rr++) {
            for (int cc = c - 1; cc <= c + 1; cc++) {
                if (cc >= 0 && cc < cols) {
                    sum_bottom += grid[rr][cc];
                }
            }
        }
        neighbor_sum[rows - 1][c] = sum_bottom;
    }

    for (r = 1; r < rows - 1; r++) {
        int sum_left = 0;
        for (int rr = r - 1; rr <= r + 1; rr++) {
            for (int cc = 0; cc <= 1; cc++) {
                sum_left += grid[rr][cc];
            }
        }
        neighbor_sum[r][0] = sum_left;

        int sum_right = 0;
        for (int rr = r - 1; rr <= r + 1; rr++) {
            for (int cc = cols - 2; cc <= cols - 1; cc++) {
                sum_right += grid[rr][cc];
            }
        }
        neighbor_sum[r][cols - 1] = sum_right;
    }

    for (r = 1; r < rows - 1; r++) {
        const int32_t *rm1 = (const int32_t *)&grid[r - 1][0];
        const int32_t *r0 = (const int32_t *)&grid[r][0];
        const int32_t *rp1 = (const int32_t *)&grid[r + 1][0];
        int32_t *out = (int32_t *)&neighbor_sum[r][0];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1(rm1 + (c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(rm1 + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(rm1 + (c + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(r0 + (c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(r0 + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(r0 + (c + 1), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1(rp1 + (c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1(rp1 + c, vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1(rp1 + (c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, d2, vl);

            __riscv_vse32_v_i32m1(out + c, sum, vl);
            c += (int)vl;
        }
    }

    return rows * cols;
}
