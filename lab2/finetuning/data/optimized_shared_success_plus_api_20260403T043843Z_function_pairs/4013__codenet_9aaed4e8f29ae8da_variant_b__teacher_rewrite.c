/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4013
 * Dataset record id: teacher::codenet_9aaed4e8f29ae8da_variant_b::grounded_direct_v1
 * sample_id: codenet_9aaed4e8f29ae8da_variant_b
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
int expand_digits_to_cost_lattice(
    const int *digits,
    int digits_size,
    const int choice_count[10],
    const int choice_values[10][4],
    int max_rows,
    int out_grid[max_rows][digits_size],
    int neighborhood[max_rows][digits_size]
) {
    int i, j, k;
    int total_rows = 1;

    if (!digits || !choice_count || !choice_values || !out_grid || !neighborhood) {
        return -1;
    }
    if (digits_size <= 0 || max_rows <= 0) {
        return -1;
    }

    for (i = 0; i < digits_size; ++i) {
        int d = digits[i];
        int options;
        int prev_rows;

        if (d < 0 || d > 9) {
            return -1;
        }

        options = choice_count[d];
        if (options <= 0 || options > 4) {
            return -1;
        }

        prev_rows = total_rows;
        if (prev_rows > max_rows / options) {
            return -1;
        }
        total_rows = prev_rows * options;

        for (j = options - 1; j >= 0; --j) {
            int base = j * prev_rows;
            for (k = 0; k < prev_rows; ++k) {
                int dst = base + k;
                int c;

                for (c = 0; c < i; ++c) {
                    out_grid[dst][c] = out_grid[k][c];
                }
                out_grid[dst][i] = choice_values[d][j];
            }
        }
    }

    for (i = 0; i < total_rows; ++i) {
        for (j = 0; j < digits_size; ++j) {
            int r0 = (i > 0) ? i - 1 : i;
            int r1 = (i + 1 < total_rows) ? i + 1 : i;
            int c0 = (j > 0) ? j - 1 : j;
            int c1 = (j + 1 < digits_size) ? j + 1 : j;
            int rr, cc;
            int sum = 0;

            for (rr = r0; rr <= r1; ++rr) {
                for (cc = c0; cc <= c1; ++cc) {
                    sum += out_grid[rr][cc];
                }
            }
            neighborhood[i][j] = sum;
        }
    }

    for (i = total_rows; i < max_rows; ++i) {
        for (j = 0; j < digits_size; ++j) {
            out_grid[i][j] = 0;
            neighborhood[i][j] = 0;
        }
    }

    return total_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_digits_to_cost_lattice(const int *digits, int digits_size, const int choice_count[10], const int choice_values[10][4], int max_rows, int out_grid[max_rows][digits_size], int neighborhood[max_rows][digits_size])
{
    int i, j, k;
    int total_rows = 1;

    if (!digits || !choice_count || !choice_values || !out_grid || !neighborhood) {
        return -1;
    }
    if (digits_size <= 0 || max_rows <= 0) {
        return -1;
    }

    for (i = 0; i < digits_size; ++i) {
        int d = digits[i];
        int options;
        int prev_rows;

        if (d < 0 || d > 9) {
            return -1;
        }

        options = choice_count[d];
        if (options <= 0 || options > 4) {
            return -1;
        }

        prev_rows = total_rows;
        if (prev_rows > max_rows / options) {
            return -1;
        }
        total_rows = prev_rows * options;

        for (j = options - 1; j >= 0; --j) {
            int base = j * prev_rows;
            for (k = 0; k < prev_rows; ++k) {
                int dst = base + k;
                int c = 0;

                while (c < i) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(i - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(&out_grid[k][c], vl);
                    __riscv_vse32_v_i32m1(&out_grid[dst][c], v, vl);
                    c += (int)vl;
                }

                out_grid[dst][i] = choice_values[d][j];
            }
        }
    }

    if (total_rows >= 3 && digits_size >= 3) {
        {
            const int *row0 = out_grid[0];
            const int *row1 = out_grid[1];
            int *nout = neighborhood[0];

            {
                int sum = 0;
                sum += row0[0];
                sum += row0[1];
                sum += row1[0];
                sum += row1[1];
                nout[0] = sum;
            }

            int c = 1;
            while (c < digits_size - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(digits_size - 1 - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(row0 + c - 1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c + 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row1 + c - 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row1 + c, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row1 + c + 1, vl), vl);
                __riscv_vse32_v_i32m1(nout + c, vsum, vl);
                c += (int)vl;
            }

            {
                int sum = 0;
                sum += row0[digits_size - 2];
                sum += row0[digits_size - 1];
                sum += row1[digits_size - 2];
                sum += row1[digits_size - 1];
                nout[digits_size - 1] = sum;
            }
        }

        for (i = 1; i < total_rows - 1; ++i) {
            const int *rowm1 = out_grid[i - 1];
            const int *row0 = out_grid[i];
            const int *rowp1 = out_grid[i + 1];
            int *nout = neighborhood[i];

            {
                int sum = 0;
                sum += rowm1[0];
                sum += rowm1[1];
                sum += row0[0];
                sum += row0[1];
                sum += rowp1[0];
                sum += rowp1[1];
                nout[0] = sum;
            }

            int c = 1;
            while (c < digits_size - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(digits_size - 1 - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(rowm1 + c - 1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(rowm1 + c, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(rowm1 + c + 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c - 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c + 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(rowp1 + c - 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(rowp1 + c, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(rowp1 + c + 1, vl), vl);
                __riscv_vse32_v_i32m1(nout + c, vsum, vl);
                c += (int)vl;
            }

            {
                int sum = 0;
                sum += rowm1[digits_size - 2];
                sum += rowm1[digits_size - 1];
                sum += row0[digits_size - 2];
                sum += row0[digits_size - 1];
                sum += rowp1[digits_size - 2];
                sum += rowp1[digits_size - 1];
                nout[digits_size - 1] = sum;
            }
        }

        {
            const int row_idx = total_rows - 1;
            const int *rowm1 = out_grid[row_idx - 1];
            const int *row0 = out_grid[row_idx];
            int *nout = neighborhood[row_idx];

            {
                int sum = 0;
                sum += rowm1[0];
                sum += rowm1[1];
                sum += row0[0];
                sum += row0[1];
                nout[0] = sum;
            }

            int c = 1;
            while (c < digits_size - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(digits_size - 1 - c));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(rowm1 + c - 1, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(rowm1 + c, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(rowm1 + c + 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c - 1, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c, vl), vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row0 + c + 1, vl), vl);
                __riscv_vse32_v_i32m1(nout + c, vsum, vl);
                c += (int)vl;
            }

            {
                int sum = 0;
                sum += rowm1[digits_size - 2];
                sum += rowm1[digits_size - 1];
                sum += row0[digits_size - 2];
                sum += row0[digits_size - 1];
                nout[digits_size - 1] = sum;
            }
        }
    } else {
        for (i = 0; i < total_rows; ++i) {
            for (j = 0; j < digits_size; ++j) {
                int r0 = (i > 0) ? i - 1 : i;
                int r1 = (i + 1 < total_rows) ? i + 1 : i;
                int c0 = (j > 0) ? j - 1 : j;
                int c1 = (j + 1 < digits_size) ? j + 1 : j;
                int rr, cc;
                int sum = 0;

                for (rr = r0; rr <= r1; ++rr) {
                    for (cc = c0; cc <= c1; ++cc) {
                        sum += out_grid[rr][cc];
                    }
                }
                neighborhood[i][j] = sum;
            }
        }
    }

    for (i = total_rows; i < max_rows; ++i) {
        int c = 0;
        while (c < digits_size) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(digits_size - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&out_grid[i][c], z, vl);
            __riscv_vse32_v_i32m1(&neighborhood[i][c], z, vl);
            c += (int)vl;
        }
    }

    return total_rows;
}
