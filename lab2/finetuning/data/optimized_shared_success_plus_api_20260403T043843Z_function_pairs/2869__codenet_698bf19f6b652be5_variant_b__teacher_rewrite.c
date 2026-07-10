/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2869
 * Dataset record id: teacher::codenet_698bf19f6b652be5_variant_b::grounded_direct_v1
 * sample_id: codenet_698bf19f6b652be5_variant_b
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
void parse_grid_and_neighborhood_sum(const char *text, int rows, int cols, int *grid, int *neighbor_sum) {
    int total = rows * cols;
    const char *p = text;

    for (int i = 0; i < total; ++i) {
        while (*p == ' ' || *p == '\n' || *p == '\t' || *p == ',') {
            ++p;
        }

        int sign = 1;
        if (*p == '-') {
            sign = -1;
            ++p;
        } else if (*p == '+') {
            ++p;
        }

        int value = 0;
        for (; *p >= '0' && *p <= '9'; ++p) {
            value = value * 10 + (*p - '0');
        }

        grid[i] = sign * value;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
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
                    acc += grid[rr * cols + cc];
                }
            }
            neighbor_sum[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void parse_grid_and_neighborhood_sum(const char *text, int rows, int cols, int *grid, int *neighbor_sum)
{
    int total = rows * cols;
    const char *p = text;

    for (int i = 0; i < total; ++i) {
        while (*p == ' ' || *p == '\n' || *p == '\t' || *p == ',') {
            ++p;
        }

        int sign = 1;
        if (*p == '-') {
            sign = -1;
            ++p;
        } else if (*p == '+') {
            ++p;
        }

        int value = 0;
        for (; *p >= '0' && *p <= '9'; ++p) {
            value = value * 10 + (*p - '0');
        }

        grid[i] = sign * value;
    }

    if (rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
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
                        acc += grid[rr * cols + cc];
                    }
                }
                neighbor_sum[r * cols + c] = acc;
            }
        }
        return;
    }

    {
        const int *row0 = grid;
        const int *row1 = grid + cols;

        neighbor_sum[0] = row0[0] + row0[1] + row1[0] + row1[1];
        for (int c = 1; c < cols - 1; ++c) {
            neighbor_sum[c] =
                row0[c - 1] + row0[c] + row0[c + 1] + row1[c - 1] + row1[c] + row1[c + 1];
        }
        neighbor_sum[cols - 1] =
            row0[cols - 2] + row0[cols - 1] + row1[cols - 2] + row1[cols - 1];
    }

    {
        const int *rowm1 = grid + (rows - 2) * cols;
        const int *rowm0 = grid + (rows - 1) * cols;
        int *out_bottom = neighbor_sum + (rows - 1) * cols;

        out_bottom[0] = rowm1[0] + rowm1[1] + rowm0[0] + rowm0[1];
        for (int c = 1; c < cols - 1; ++c) {
            out_bottom[c] = rowm1[c - 1] + rowm1[c] + rowm1[c + 1] + rowm0[c - 1] +
                            rowm0[c] + rowm0[c + 1];
        }
        out_bottom[cols - 1] =
            rowm1[cols - 2] + rowm1[cols - 1] + rowm0[cols - 2] + rowm0[cols - 1];
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *up = grid + (r - 1) * cols;
        const int *mid = up + cols;
        const int *down = mid + cols;
        int *out = neighbor_sum + r * cols;

        out[0] = up[0] + up[1] + mid[0] + mid[1] + down[0] + down[1];
        out[cols - 1] = up[cols - 2] + up[cols - 1] + mid[cols - 2] + mid[cols - 1] +
                        down[cols - 2] + down[cols - 1];
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *up = (const int32_t *)(grid + (r - 1) * cols);
        const int32_t *mid = (const int32_t *)(grid + r * cols);
        const int32_t *down = (const int32_t *)(grid + (r + 1) * cols);
        int32_t *out = (int32_t *)(neighbor_sum + r * cols);

        int c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t sum = __riscv_vle32_v_i32m1(up + (c - 1), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + c, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(up + (c + 1), vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + (c - 1), vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + c, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(mid + (c + 1), vl), vl);

            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + (c - 1), vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + c, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vle32_v_i32m1(down + (c + 1), vl), vl);

            __riscv_vse32_v_i32m1(out + c, sum, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }
    }
}
