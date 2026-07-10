/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4746
 * Dataset record id: teacher::codenet_b8b678f9c723ab5d_variant_b::grounded_direct_v1
 * sample_id: codenet_b8b678f9c723ab5d_variant_b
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
int parse_grid_and_boxsum(const char *text, int rows, int cols, int grid[rows][cols], int boxsum[rows][cols]) {
    int r = 0;
    int c = 0;
    int p = 0;
    int parsed = 0;

    if (!text || rows <= 0 || cols <= 0) {
        return 0;
    }

    while (r < rows) {
        c = 0;
        while (c < cols) {
            int sign = 1;
            int value = 0;
            int has_digit = 0;
            char ch = text[p];

            while (ch != '\0' && ch != '-' && (ch < '0' || ch > '9')) {
                p++;
                ch = text[p];
            }

            if (ch == '-') {
                sign = -1;
                p++;
                ch = text[p];
            }

            while (ch >= '0' && ch <= '9') {
                value = value * 10 + (ch - '0');
                has_digit = 1;
                p++;
                ch = text[p];
            }

            if (has_digit) {
                grid[r][c] = sign * value;
                parsed++;
            } else {
                grid[r][c] = 0;
            }

            c++;
        }
        r++;
    }

    r = 0;
    while (r < rows) {
        c = 0;
        while (c < cols) {
            int dr = -1;
            int sum = 0;

            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            sum += grid[rr][cc];
                        }
                        dc++;
                    }
                }
                dr++;
            }

            boxsum[r][c] = sum;
            c++;
        }
        r++;
    }

    return parsed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_grid_and_boxsum(const char *text, int rows, int cols, int grid[rows][cols], int boxsum[rows][cols])
{
    int r = 0;
    int c = 0;
    int p = 0;
    int parsed = 0;

    if (!text || rows <= 0 || cols <= 0) {
        return 0;
    }

    while (r < rows) {
        c = 0;
        while (c < cols) {
            int sign = 1;
            int value = 0;
            int has_digit = 0;
            char ch = text[p];

            while (ch != '\0' && ch != '-' && (ch < '0' || ch > '9')) {
                p++;
                ch = text[p];
            }

            if (ch == '-') {
                sign = -1;
                p++;
                ch = text[p];
            }

            while (ch >= '0' && ch <= '9') {
                value = value * 10 + (ch - '0');
                has_digit = 1;
                p++;
                ch = text[p];
            }

            if (has_digit) {
                grid[r][c] = sign * value;
                parsed++;
            } else {
                grid[r][c] = 0;
            }

            c++;
        }
        r++;
    }

    if (rows < 3 || cols < 3) {
        r = 0;
        while (r < rows) {
            c = 0;
            while (c < cols) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr >= 0 && rr < rows) {
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = c + dc;
                            if (cc >= 0 && cc < cols) {
                                sum += grid[rr][cc];
                            }
                        }
                    }
                }
                boxsum[r][c] = sum;
                c++;
            }
            r++;
        }
        return parsed;
    }

    // Top edge row.
    r = 0;
    c = 0;
    while (c < cols) {
        int sum = 0;
        for (int dr = 0; dr <= 1; ++dr) {
            int rr = r + dr;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc >= 0 && cc < cols) {
                    sum += grid[rr][cc];
                }
            }
        }
        boxsum[r][c] = sum;
        c++;
    }

    // Middle rows.
    for (r = 1; r < rows - 1; ++r) {
        const int32_t *rowm1_base = (const int32_t *)&grid[r - 1][0];
        const int32_t *row0_base = (const int32_t *)&grid[r][0];
        const int32_t *rowp1_base = (const int32_t *)&grid[r + 1][0];

        boxsum[r][0] = (int)(rowm1_base[0] + rowm1_base[1] + row0_base[0] + row0_base[1] + rowp1_base[0] + rowp1_base[1]);

        c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *rowm1 = rowm1_base + (c - 1);
            const int32_t *row0 = row0_base + (c - 1);
            const int32_t *rowp1 = rowp1_base + (c - 1);

            vint32m1_t a0 = __riscv_vle32_v_i32m1(rowm1, vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(rowm1 + 1, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(rowm1 + 2, vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1(row0, vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row0 + 1, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row0 + 2, vl);
            vint32m1_t c0 = __riscv_vle32_v_i32m1(rowp1, vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1(rowp1 + 1, vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1(rowp1 + 2, vl);

            vint32m1_t top = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a0, a1, vl), a2, vl);
            vint32m1_t mid = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b0, b1, vl), b2, vl);
            vint32m1_t bot = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(c0, c1, vl), c2, vl);
            vint32m1_t acc = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(top, mid, vl), bot, vl);

            __riscv_vse32_v_i32m1((int32_t *)&boxsum[r][c], acc, vl);
            c += (int)vl;
        }

        const int last = cols - 1;
        boxsum[r][last] = (int)(rowm1_base[last - 1] + rowm1_base[last] + row0_base[last - 1] + row0_base[last] + rowp1_base[last - 1] + rowp1_base[last]);
    }

    // Bottom edge row.
    r = rows - 1;
    c = 0;
    while (c < cols) {
        int sum = 0;
        for (int dr = -1; dr <= 0; ++dr) {
            int rr = r + dr;
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc >= 0 && cc < cols) {
                    sum += grid[rr][cc];
                }
            }
        }
        boxsum[r][c] = sum;
        c++;
    }

    return parsed;
}
