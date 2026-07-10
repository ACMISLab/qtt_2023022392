/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7224
 * Dataset record id: teacher::codenet_1c88fe4af4edd253_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1c88fe4af4edd253_variant_b
 * split: val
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
void radix_digit_neighborhood_accumulate(const unsigned int *matrix, int rows, int cols, unsigned int radix, unsigned int *out) {
    if (!matrix || !out || rows <= 0 || cols <= 0 || radix < 2) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            unsigned int neighborhood_sum = 0;
            unsigned int neighborhood_count = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            unsigned int v = matrix[rr * cols + cc];
                            unsigned int digits = 1;
                            while (v >= radix) {
                                v /= radix;
                                digits++;
                            }
                            neighborhood_sum += digits;
                            neighborhood_count++;
                        }
                        cc++;
                    }
                }
                rr++;
            }

            unsigned int self_v = matrix[r * cols + c];
            unsigned int self_digits = 1;
            while (self_v >= radix) {
                self_v /= radix;
                self_digits++;
            }

            out[r * cols + c] = neighborhood_sum * self_digits + neighborhood_count;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void radix_digit_neighborhood_accumulate(const unsigned int *matrix, int rows, int cols, unsigned int radix, unsigned int *out)
{
    if (!matrix || !out || rows <= 0 || cols <= 0 || radix < 2) {
        return;
    }

    int32_t row_prev[cols];
    int32_t row_curr[cols];
    int32_t row_next[cols];
    int32_t neighborhood_sum_row[cols];

    int c = 0;
    while (c < cols) {
        row_prev[c] = 0;
        c++;
    }

    c = 0;
    while (c < cols) {
        unsigned int v = matrix[c];
        unsigned int digits = 1;
        while (v >= radix) {
            v /= radix;
            digits++;
        }
        row_curr[c] = (int32_t)digits;
        c++;
    }

    if (rows > 1) {
        c = 0;
        while (c < cols) {
            unsigned int v = matrix[cols + c];
            unsigned int digits = 1;
            while (v >= radix) {
                v /= radix;
                digits++;
            }
            row_next[c] = (int32_t)digits;
            c++;
        }
    } else {
        c = 0;
        while (c < cols) {
            row_next[c] = 0;
            c++;
        }
    }

    int r = 0;
    while (r < rows) {
        if (cols == 1) {
            neighborhood_sum_row[0] = row_prev[0] + row_curr[0] + row_next[0];
        } else {
            int last = cols - 1;
            neighborhood_sum_row[0] =
                row_prev[0] + row_prev[1] +
                row_curr[0] + row_curr[1] +
                row_next[0] + row_next[1];

            neighborhood_sum_row[last] =
                row_prev[last - 1] + row_prev[last] +
                row_curr[last - 1] + row_curr[last] +
                row_next[last - 1] + row_next[last];

            int cc = 1;
            while (cc < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - cc));

                vint32m1_t p0 = __riscv_vle32_v_i32m1(&row_prev[cc - 1], vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1(&row_prev[cc], vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1(&row_prev[cc + 1], vl);
                vint32m1_t ps = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(p0, p1, vl), p2, vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1(&row_curr[cc - 1], vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1(&row_curr[cc], vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1(&row_curr[cc + 1], vl);
                vint32m1_t cs = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(c0, c1, vl), c2, vl);

                vint32m1_t n0 = __riscv_vle32_v_i32m1(&row_next[cc - 1], vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1(&row_next[cc], vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1(&row_next[cc + 1], vl);
                vint32m1_t ns = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(n0, n1, vl), n2, vl);

                vint32m1_t total = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(ps, cs, vl), ns, vl);
                __riscv_vse32_v_i32m1(&neighborhood_sum_row[cc], total, vl);

                cc += (int)vl;
            }
        }

        int row_neighbors = 1;
        if (r > 0) {
            row_neighbors++;
        }
        if (r + 1 < rows) {
            row_neighbors++;
        }

        int base = r * cols;
        if (cols == 1) {
            unsigned int neighborhood_count = (unsigned int)row_neighbors;
            out[base] =
                (unsigned int)((unsigned int)neighborhood_sum_row[0] * (unsigned int)row_curr[0] + neighborhood_count);
        } else {
            int last = cols - 1;
            unsigned int count_edge = (unsigned int)(row_neighbors * 2);
            unsigned int count_mid = (unsigned int)(row_neighbors * 3);

            out[base] =
                (unsigned int)((unsigned int)neighborhood_sum_row[0] * (unsigned int)row_curr[0] + count_edge);
            out[base + last] =
                (unsigned int)((unsigned int)neighborhood_sum_row[last] * (unsigned int)row_curr[last] + count_edge);

            int cc = 1;
            while (cc < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - cc));
                vint32m1_t vsum = __riscv_vle32_v_i32m1(&neighborhood_sum_row[cc], vl);
                vint32m1_t vself = __riscv_vle32_v_i32m1(&row_curr[cc], vl);
                vint32m1_t vout = __riscv_vmul_vv_i32m1(vsum, vself, vl);
                vout = __riscv_vadd_vx_i32m1(vout, (int32_t)count_mid, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out + base + cc), vout, vl);
                cc += (int)vl;
            }
        }

        r++;
        if (r >= rows) {
            break;
        }

        c = 0;
        while (c < cols) {
            row_prev[c] = row_curr[c];
            row_curr[c] = row_next[c];
            c++;
        }

        if (r + 1 < rows) {
            int src_row = r + 1;
            c = 0;
            while (c < cols) {
                unsigned int v = matrix[src_row * cols + c];
                unsigned int digits = 1;
                while (v >= radix) {
                    v /= radix;
                    digits++;
                }
                row_next[c] = (int32_t)digits;
                c++;
            }
        } else {
            c = 0;
            while (c < cols) {
                row_next[c] = 0;
                c++;
            }
        }
    }
}
