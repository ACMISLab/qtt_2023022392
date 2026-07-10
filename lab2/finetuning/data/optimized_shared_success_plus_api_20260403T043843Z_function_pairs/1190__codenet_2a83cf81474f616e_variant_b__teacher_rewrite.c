/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1190
 * Dataset record id: teacher::codenet_2a83cf81474f616e_variant_b::grounded_direct_v1
 * sample_id: codenet_2a83cf81474f616e_variant_b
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
void prime_neighbor_accumulate_2d(const int *src, int rows, int cols, int max_value, unsigned char *is_prime, int *dst) {
    if (src == 0 || is_prime == 0 || dst == 0 || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (is_prime[p]) {
            for (int x = p * p; x <= max_value; x += p) {
                is_prime[x] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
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
                    int v = src[rr * cols + cc];
                    if (v >= 0 && v <= max_value && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            dst[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighbor_accumulate_2d(const int *src, int rows, int cols, int max_value, unsigned char *is_prime, int *dst)
{
    if (src == 0 || is_prime == 0 || dst == 0 || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= max_value / p; ++p) {
        if (is_prime[p]) {
            for (int x = p * p; x <= max_value; x += p) {
                is_prime[x] = 0;
            }
        }
    }

    int prev_buf[cols];
    int curr_buf[cols];
    int next_buf[cols];
    int *prev_row = prev_buf;
    int *curr_row = curr_buf;
    int *next_row = next_buf;

    for (int c = 0; c < cols; ++c) {
        prev_row[c] = 0;
    }
    for (int c = 0; c < cols; ++c) {
        int v = src[c];
        curr_row[c] = (v >= 0 && v <= max_value && is_prime[v]) ? v : 0;
    }
    if (rows > 1) {
        int base1 = cols;
        for (int c = 0; c < cols; ++c) {
            int v = src[base1 + c];
            next_row[c] = (v >= 0 && v <= max_value && is_prime[v]) ? v : 0;
        }
    } else {
        for (int c = 0; c < cols; ++c) {
            next_row[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;

        if (cols == 1) {
            dst[base] = prev_row[0] + curr_row[0] + next_row[0];
        } else if (cols == 2) {
            int sum2 = prev_row[0] + prev_row[1] + curr_row[0] + curr_row[1] + next_row[0] + next_row[1];
            dst[base] = sum2;
            dst[base + 1] = sum2;
        } else {
            int left_sum = prev_row[0] + prev_row[1] + curr_row[0] + curr_row[1] + next_row[0] + next_row[1];
            dst[base] = left_sum;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t p_l = __riscv_vle32_v_i32m1(prev_row + c - 1, vl);
                vint32m1_t p_m = __riscv_vle32_v_i32m1(prev_row + c, vl);
                vint32m1_t p_r = __riscv_vle32_v_i32m1(prev_row + c + 1, vl);
                vint32m1_t sumv = __riscv_vadd_vv_i32m1(p_l, p_m, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, p_r, vl);

                vint32m1_t c_l = __riscv_vle32_v_i32m1(curr_row + c - 1, vl);
                vint32m1_t c_m = __riscv_vle32_v_i32m1(curr_row + c, vl);
                vint32m1_t c_r = __riscv_vle32_v_i32m1(curr_row + c + 1, vl);
                vint32m1_t c_s = __riscv_vadd_vv_i32m1(c_l, c_m, vl);
                c_s = __riscv_vadd_vv_i32m1(c_s, c_r, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, c_s, vl);

                vint32m1_t n_l = __riscv_vle32_v_i32m1(next_row + c - 1, vl);
                vint32m1_t n_m = __riscv_vle32_v_i32m1(next_row + c, vl);
                vint32m1_t n_r = __riscv_vle32_v_i32m1(next_row + c + 1, vl);
                vint32m1_t n_s = __riscv_vadd_vv_i32m1(n_l, n_m, vl);
                n_s = __riscv_vadd_vv_i32m1(n_s, n_r, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, n_s, vl);

                __riscv_vse32_v_i32m1(dst + base + c, sumv, vl);
                c += (int)vl;
            }

            int right = cols - 1;
            int right_sum = prev_row[right - 1] + prev_row[right] + curr_row[right - 1] + curr_row[right]
                          + next_row[right - 1] + next_row[right];
            dst[base + right] = right_sum;
        }

        int *tmp = prev_row;
        prev_row = curr_row;
        curr_row = next_row;
        next_row = tmp;

        int rr = r + 2;
        if (rr < rows) {
            int src_base = rr * cols;
            for (int cc = 0; cc < cols; ++cc) {
                int v = src[src_base + cc];
                next_row[cc] = (v >= 0 && v <= max_value && is_prime[v]) ? v : 0;
            }
        } else {
            for (int cc = 0; cc < cols; ++cc) {
                next_row[cc] = 0;
            }
        }
    }
}
