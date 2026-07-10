/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5317
 * Dataset record id: teacher::codenet_d3590a3a42a8e167_variant_b::grounded_direct_v1
 * sample_id: codenet_d3590a3a42a8e167_variant_b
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
int increment_matrix_and_accumulate_neighbors(int rows, int cols, int digits[rows][cols], int neigh_sum[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    int carry = 1;
    for (int r = rows - 1; r >= 0; --r) {
        for (int c = cols - 1; c >= 0; --c) {
            int v = digits[r][c] + carry;
            if (v >= 10) {
                digits[r][c] = v - 10;
                carry = 1;
            } else {
                digits[r][c] = v;
                carry = 0;
            }
        }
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
                    sum += digits[rr][cc];
                }
            }
            neigh_sum[r][c] = sum;
        }
    }

    return carry;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int increment_matrix_and_accumulate_neighbors(int rows, int cols, int digits[rows][cols], int neigh_sum[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return -1;
    }

    int carry = 1;
    for (int r = rows - 1; r >= 0; --r) {
        for (int c = cols - 1; c >= 0; --c) {
            int v = digits[r][c] + carry;
            if (v >= 10) {
                digits[r][c] = v - 10;
                carry = 1;
            } else {
                digits[r][c] = v;
                carry = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_above = (r > 0) ? digits[r - 1] : (const int *)0;
        const int *row_mid = digits[r];
        const int *row_below = (r + 1 < rows) ? digits[r + 1] : (const int *)0;
        int *out = neigh_sum[r];

        int prev_vert_last = 0;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t v_vert = __riscv_vle32_v_i32m1(row_mid + c, vl);
            if (row_above) {
                v_vert = __riscv_vadd_vv_i32m1(v_vert, __riscv_vle32_v_i32m1(row_above + c, vl), vl);
            }
            if (row_below) {
                v_vert = __riscv_vadd_vv_i32m1(v_vert, __riscv_vle32_v_i32m1(row_below + c, vl), vl);
            }

            int next_vert = 0;
            int next_c = c + (int)vl;
            if (next_c < cols) {
                next_vert = row_mid[next_c];
                if (row_above) {
                    next_vert += row_above[next_c];
                }
                if (row_below) {
                    next_vert += row_below[next_c];
                }
            }

            vint32m1_t v_left = __riscv_vslide1up_vx_i32m1(v_vert, prev_vert_last, vl);
            vint32m1_t v_right = __riscv_vslide1down_vx_i32m1(v_vert, next_vert, vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_vert, v_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

            __riscv_vse32_v_i32m1(out + c, v_sum, vl);

            prev_vert_last =
                __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(v_vert, vl - 1, vl));
            c += (int)vl;
        }
    }

    return carry;
}
