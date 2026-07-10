/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5114
 * Dataset record id: teacher::codenet_c8ce5da83e4a62f1_variant_b::grounded_direct_v1
 * sample_id: codenet_c8ce5da83e4a62f1_variant_b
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
int build_neighbor_sums_from_ascii(const char *text, int text_len, int rows, int cols, int values[rows][cols], int sums[rows][cols]) {
    int p = 0;
    int parsed = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sign = 1;
            int v = 0;
            int has_digit = 0;

            while (p < text_len) {
                char ch = text[p];
                if ((ch >= '0' && ch <= '9') || ch == '-') {
                    break;
                }
                ++p;
            }

            if (p < text_len && text[p] == '-') {
                sign = -1;
                ++p;
            }

            while (p < text_len && text[p] >= '0' && text[p] <= '9') {
                v = (v << 3) + (v << 1) + (text[p] - '0');
                has_digit = 1;
                ++p;
            }

            values[r][c] = has_digit ? v * sign : 0;
            parsed += has_digit;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += values[rr][cc];
                }
            }
            sums[r][c] = acc;
        }
    }

    return parsed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_neighbor_sums_from_ascii(const char *text, int text_len, int rows, int cols, int values[rows][cols], int sums[rows][cols])
{
    int p = 0;
    int parsed = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sign = 1;
            int v = 0;
            int has_digit = 0;

            while (p < text_len) {
                char ch = text[p];
                if ((ch >= '0' && ch <= '9') || ch == '-') {
                    break;
                }
                ++p;
            }

            if (p < text_len && text[p] == '-') {
                sign = -1;
                ++p;
            }

            while (p < text_len && text[p] >= '0' && text[p] <= '9') {
                v = (v << 3) + (v << 1) + (text[p] - '0');
                has_digit = 1;
                ++p;
            }

            values[r][c] = has_digit ? v * sign : 0;
            parsed += has_digit;
        }
    }

    int do_vec = (rows >= 3 && cols >= 3);

    if (do_vec) {
        for (int r = 1; r < rows - 1; ++r) {
            int c = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t t0 = __riscv_vle32_v_i32m1(&values[r - 1][c - 1], vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(&values[r - 1][c], vl);
                vint32m1_t t2 = __riscv_vle32_v_i32m1(&values[r - 1][c + 1], vl);

                vint32m1_t m0 = __riscv_vle32_v_i32m1(&values[r][c - 1], vl);
                vint32m1_t m1 = __riscv_vle32_v_i32m1(&values[r][c], vl);
                vint32m1_t m2 = __riscv_vle32_v_i32m1(&values[r][c + 1], vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(&values[r + 1][c - 1], vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(&values[r + 1][c], vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(&values[r + 1][c + 1], vl);

                vint32m1_t acc = __riscv_vadd_vv_i32m1(t0, t1, vl);
                acc = __riscv_vadd_vv_i32m1(acc, t2, vl);
                acc = __riscv_vadd_vv_i32m1(acc, m0, vl);
                acc = __riscv_vadd_vv_i32m1(acc, m1, vl);
                acc = __riscv_vadd_vv_i32m1(acc, m2, vl);
                acc = __riscv_vadd_vv_i32m1(acc, b0, vl);
                acc = __riscv_vadd_vv_i32m1(acc, b1, vl);
                acc = __riscv_vadd_vv_i32m1(acc, b2, vl);

                __riscv_vse32_v_i32m1(&sums[r][c], acc, vl);

                c += (int)vl;
                remaining -= (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (do_vec && r > 0 && r < rows - 1 && c > 0 && c < cols - 1) {
                continue;
            }

            int acc = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = c - 1; cc <= c + 1; ++cc) {
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    acc += values[rr][cc];
                }
            }
            sums[r][c] = acc;
        }
    }

    return parsed;
}
