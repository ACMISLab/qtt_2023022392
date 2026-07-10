/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0402
 * Dataset record id: teacher::codenet_086a309aadd65c20_variant_b::grounded_direct_v1
 * sample_id: codenet_086a309aadd65c20_variant_b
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
void prime_weighted_neighborhood_sum(int rows, int cols, const int input[rows][cols], int output[rows][cols]) {
    int i, j;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prime_rank[cols];
    for (i = 0; i < cols; ++i) {
        prime_rank[i] = 1;
    }
    if (cols > 0) {
        prime_rank[0] = 0;
    }
    if (cols > 1) {
        prime_rank[1] = 0;
    }

    for (i = 2; i <= cols / i; ++i) {
        if (prime_rank[i]) {
            for (j = i + i; j < cols; j += i) {
                prime_rank[j] = 0;
            }
        }
    }

    int rank = 1;
    for (i = 2; i < cols; ++i) {
        if (prime_rank[i]) {
            prime_rank[i] = rank++;
        }
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            int acc = 0;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;
            int r, c;

            for (r = r0; r <= r1; ++r) {
                for (c = c0; c <= c1; ++c) {
                    if (prime_rank[c] > 0) {
                        acc += input[r][c] * prime_rank[c];
                    }
                }
            }

            output[i][j] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_weighted_neighborhood_sum(int rows, int cols, const int input[rows][cols], int output[rows][cols])
{
    int i, j;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prime_rank[cols];
    int idx = 0;
    while (idx < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - idx));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(&prime_rank[idx], ones, vl);
        idx += (int)vl;
    }

    if (cols > 0) {
        prime_rank[0] = 0;
    }
    if (cols > 1) {
        prime_rank[1] = 0;
    }

    for (i = 2; i <= cols / i; ++i) {
        if (prime_rank[i]) {
            for (j = i + i; j < cols; j += i) {
                prime_rank[j] = 0;
            }
        }
    }

    int rank = 1;
    for (i = 2; i < cols; ++i) {
        if (prime_rank[i]) {
            prime_rank[i] = rank++;
        }
    }

    int weighted_rows[3][cols];

    for (i = 0; i < rows; ++i) {
        int r0 = (i > 0) ? (i - 1) : i;
        int r1 = (i + 1 < rows) ? (i + 1) : i;
        int row_count = r1 - r0 + 1;
        int rr;

        for (rr = 0; rr < row_count; ++rr) {
            int r = r0 + rr;
            const int *in_row = input[r];
            int *w_row = weighted_rows[rr];

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vin = __riscv_vle32_v_i32m1((const int32_t *)(in_row + c), vl);
                vint32m1_t wr = __riscv_vle32_v_i32m1((const int32_t *)(prime_rank + c), vl);
                vint32m1_t vout = __riscv_vmul_vv_i32m1(vin, wr, vl);
                __riscv_vse32_v_i32m1((int32_t *)(w_row + c), vout, vl);
                c += (int)vl;
            }
        }

        if (cols == 1) {
            int acc = 0;
            for (rr = 0; rr < row_count; ++rr) {
                acc += weighted_rows[rr][0];
            }
            output[i][0] = acc;
            continue;
        }

        int acc0 = 0;
        for (rr = 0; rr < row_count; ++rr) {
            acc0 += weighted_rows[rr][0] + weighted_rows[rr][1];
        }
        output[i][0] = acc0;

        j = 1;
        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (rr = 0; rr < row_count; ++rr) {
                vint32m1_t vleft = __riscv_vle32_v_i32m1(&weighted_rows[rr][j - 1], vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(&weighted_rows[rr][j], vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(&weighted_rows[rr][j + 1], vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vsum, vl);
            }

            __riscv_vse32_v_i32m1(&output[i][j], vacc, vl);
            j += (int)vl;
        }

        int accl = 0;
        for (rr = 0; rr < row_count; ++rr) {
            accl += weighted_rows[rr][cols - 2] + weighted_rows[rr][cols - 1];
        }
        output[i][cols - 1] = accl;
    }
}
