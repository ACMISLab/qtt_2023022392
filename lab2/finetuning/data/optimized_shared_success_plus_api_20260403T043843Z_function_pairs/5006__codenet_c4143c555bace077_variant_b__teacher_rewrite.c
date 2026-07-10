/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5006
 * Dataset record id: teacher::codenet_c4143c555bace077_variant_b::grounded_direct_v1
 * sample_id: codenet_c4143c555bace077_variant_b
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
void mark_multiples_and_neighborhood(int rows, int cols, int step,
                                     int state[rows][cols],
                                     int neighborhood_sum[rows][cols]) {
    if (rows <= 0 || cols <= 0 || step <= 0) {
        return;
    }

    int total = rows * cols;
    for (int idx = step * 2; idx < total; idx += step) {
        int r = idx / cols;
        int c = idx % cols;
        state[r][c] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += state[rr][cc];
                }
            }

            neighborhood_sum[r][c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_multiples_and_neighborhood(int rows, int cols, int step, int state[rows][cols], int neighborhood_sum[rows][cols])
{
    if (rows <= 0 || cols <= 0 || step <= 0) {
        return;
    }

    int total = rows * cols;
    int start = step * 2;
    if (start < total) {
        int count = (total - 1 - start) / step + 1;
        int *flat = &state[0][0] + start;
        long byte_stride = (long)step * (long)sizeof(int);
        int *ptr = flat;
        int remaining = count;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(ptr, byte_stride, zeros, vl);
            ptr += (int)vl * step;
            remaining -= (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 4) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += state[rr][cc];
                    }
                }
                neighborhood_sum[r][c] = sum;
            }
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = 0;
            int c1 = 1;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += state[rr][cc];
                }
            }
            neighborhood_sum[r][c] = sum;
        }

        int *rowm1 = state[r - 1];
        int *row0 = state[r];
        int *rowp1 = state[r + 1];
        int *out = neighborhood_sum[r];

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t a0 = __riscv_vle32_v_i32m1(rowm1 + (c - 1), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1(rowm1 + c, vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1(rowm1 + (c + 1), vl);

            vint32m1_t b0 = __riscv_vle32_v_i32m1(row0 + (c - 1), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1(row0 + c, vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1(row0 + (c + 1), vl);

            vint32m1_t d0 = __riscv_vle32_v_i32m1(rowp1 + (c - 1), vl);
            vint32m1_t d1 = __riscv_vle32_v_i32m1(rowp1 + c, vl);
            vint32m1_t d2 = __riscv_vle32_v_i32m1(rowp1 + (c + 1), vl);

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
            int c = cols - 1;
            int sum = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = cols - 2;
            int c1 = cols - 1;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += state[rr][cc];
                }
            }
            neighborhood_sum[r][c] = sum;
        }
    }
}
