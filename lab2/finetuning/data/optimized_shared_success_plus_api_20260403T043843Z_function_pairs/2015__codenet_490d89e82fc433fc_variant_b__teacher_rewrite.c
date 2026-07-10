/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2015
 * Dataset record id: teacher::codenet_490d89e82fc433fc_variant_b::grounded_direct_v1
 * sample_id: codenet_490d89e82fc433fc_variant_b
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
int parse_pairs_and_neighbor_sum(const char lines[][128], int rows, int out[][3]) {
    int r, c;

    if (rows <= 0) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        int first = 0;
        int second = 0;
        int sign_first = 1;
        int sign_second = 1;
        int section = 0;
        int seen_digit = 0;

        for (c = 0; c < 128 && lines[r][c] != '\0'; ++c) {
            char ch = lines[r][c];

            if (section == 0) {
                if (ch == '-' && !seen_digit) {
                    sign_first = -1;
                } else if (ch >= '0' && ch <= '9') {
                    first = first * 10 + (ch - '0');
                    seen_digit = 1;
                } else if (ch == ' ' && seen_digit) {
                    section = 1;
                    seen_digit = 0;
                }
            } else {
                if (ch == '-' && !seen_digit) {
                    sign_second = -1;
                } else if (ch >= '0' && ch <= '9') {
                    second = second * 10 + (ch - '0');
                    seen_digit = 1;
                } else if (ch == ' ' && seen_digit) {
                    break;
                }
            }
        }

        out[r][0] = first * sign_first;
        out[r][1] = second * sign_second;
    }

    for (r = 0; r < rows; ++r) {
        int rr;
        int acc = 0;
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (rr = r0; rr <= r1; ++rr) {
            acc += out[rr][0] + out[rr][1];
        }

        out[r][2] = acc;
    }

    return rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_pairs_and_neighbor_sum(const char lines[][128], int rows, int out[][3])
{
    int r, c;

    if (rows <= 0) {
        return 0;
    }

    int sum01[rows];

    for (r = 0; r < rows; ++r) {
        int first = 0;
        int second = 0;
        int sign_first = 1;
        int sign_second = 1;
        int section = 0;
        int seen_digit = 0;

        for (c = 0; c < 128 && lines[r][c] != '\0'; ++c) {
            char ch = lines[r][c];

            if (section == 0) {
                if (ch == '-' && !seen_digit) {
                    sign_first = -1;
                } else if (ch >= '0' && ch <= '9') {
                    first = first * 10 + (ch - '0');
                    seen_digit = 1;
                } else if (ch == ' ' && seen_digit) {
                    section = 1;
                    seen_digit = 0;
                }
            } else {
                if (ch == '-' && !seen_digit) {
                    sign_second = -1;
                } else if (ch >= '0' && ch <= '9') {
                    second = second * 10 + (ch - '0');
                    seen_digit = 1;
                } else if (ch == ' ' && seen_digit) {
                    break;
                }
            }
        }

        out[r][0] = first * sign_first;
        out[r][1] = second * sign_second;
        sum01[r] = out[r][0] + out[r][1];
    }

    if (rows == 1) {
        out[0][2] = sum01[0];
    } else {
        out[0][2] = sum01[0] + sum01[1];
        out[rows - 1][2] = sum01[rows - 2] + sum01[rows - 1];

        int i = 1;
        int n = rows - 1;
        const ptrdiff_t out_stride = (ptrdiff_t)3 * (ptrdiff_t)sizeof(int);
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t v_prev = __riscv_vle32_v_i32m1(&sum01[i - 1], vl);
            vint32m1_t v_curr = __riscv_vle32_v_i32m1(&sum01[i], vl);
            vint32m1_t v_next = __riscv_vle32_v_i32m1(&sum01[i + 1], vl);
            vint32m1_t v_acc = __riscv_vadd_vv_i32m1(v_prev, v_curr, vl);
            v_acc = __riscv_vadd_vv_i32m1(v_acc, v_next, vl);
            __riscv_vsse32_v_i32m1((int32_t *)&out[i][2], out_stride, v_acc, vl);
            i += (int)vl;
        }
    }

    return rows;
}
