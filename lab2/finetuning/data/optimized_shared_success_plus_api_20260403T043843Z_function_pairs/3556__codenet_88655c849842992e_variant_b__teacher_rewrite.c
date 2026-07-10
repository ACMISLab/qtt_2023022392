/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3556
 * Dataset record id: teacher::codenet_88655c849842992e_variant_b::grounded_direct_v1
 * sample_id: codenet_88655c849842992e_variant_b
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
int build_sieve_neighborhood_matrix(int rows, int cols, int base,
                                    unsigned char composite[rows][cols],
                                    int neighbor_sum[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (base < 0) {
        return -1;
    }
    if (rows > 2147483647 / cols) {
        return -1;
    }

    int total = rows * cols;
    long long max_value = (long long)base + (long long)total - 1;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            long long value = (long long)base + (long long)r * cols + c;
            composite[r][c] = (value < 2) ? 1 : 0;
            neighbor_sum[r][c] = 0;
        }
    }

    for (int p = 2; (long long)p * p <= max_value; ++p) {
        int is_prime = 1;
        for (int d = 2; (long long)d * d <= p; ++d) {
            if (p % d == 0) {
                is_prime = 0;
                break;
            }
        }
        if (!is_prime) {
            continue;
        }

        long long first = ((long long)base + p - 1) / p * p;
        long long min_multiple = (long long)p * 2;
        if (first < min_multiple) {
            first = min_multiple;
        }

        for (long long v = first; v <= max_value; v += p) {
            long long idx = v - base;
            if (idx >= 0 && idx < total) {
                int r = (int)(idx / cols);
                int c = (int)(idx % cols);
                composite[r][c] = 1;
            }
        }
    }

    int prime_like_count = 0;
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
                    sum += composite[rr][cc] ? 1 : 0;
                }
            }
            neighbor_sum[r][c] = sum;
            if (composite[r][c] == 0) {
                ++prime_like_count;
            }
        }
    }

    return prime_like_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_sieve_neighborhood_matrix(int rows, int cols, int base, unsigned char composite[rows][cols], int neighbor_sum[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (base < 0) {
        return -1;
    }
    if (rows > 2147483647 / cols) {
        return -1;
    }

    int total = rows * cols;
    long long max_value = (long long)base + (long long)total - 1;

    for (int r = 0; r < rows; ++r) {
        long long row_base = (long long)base + (long long)r * (long long)cols;
        for (int c = 0; c < cols; ++c) {
            long long value = row_base + (long long)c;
            composite[r][c] = (value < 2) ? 1 : 0;
        }

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&neighbor_sum[r][c], z, vl);
            c += (int)vl;
        }
    }

    for (int p = 2; (long long)p * (long long)p <= max_value; ++p) {
        if ((p & 1) == 0 && p != 2) {
            continue;
        }

        int is_prime = 1;
        for (int d = 3; (long long)d * (long long)d <= p; d += 2) {
            if (p % d == 0) {
                is_prime = 0;
                break;
            }
        }
        if (!is_prime) {
            continue;
        }

        long long first = ((long long)base + p - 1) / p * p;
        long long min_multiple = (long long)p * 2;
        if (first < min_multiple) {
            first = min_multiple;
        }

        for (long long v = first; v <= max_value; v += p) {
            long long idx = v - (long long)base;
            if (idx >= 0 && idx < total) {
                int r = (int)(idx / cols);
                int c = (int)(idx % cols);
                composite[r][c] = 1;
            }
        }
    }

    int prime_like_count = 0;
    int prev_row[cols];
    int curr_row[cols];
    int next_row[cols];

    for (int r = 0; r < rows; ++r) {
        int has_prev = (r > 0);
        int has_next = (r + 1 < rows);

        for (int c = 0; c < cols; ++c) {
            prev_row[c] = has_prev ? (composite[r - 1][c] ? 1 : 0) : 0;
            curr_row[c] = composite[r][c] ? 1 : 0;
            next_row[c] = has_next ? (composite[r + 1][c] ? 1 : 0) : 0;
            if (curr_row[c] == 0) {
                ++prime_like_count;
            }
        }

        if (cols == 1) {
            neighbor_sum[r][0] = prev_row[0] + curr_row[0] + next_row[0];
            continue;
        }

        neighbor_sum[r][0] =
            prev_row[0] + prev_row[1] +
            curr_row[0] + curr_row[1] +
            next_row[0] + next_row[1];

        if (cols > 2) {
            int c = 1;
            int remaining = cols - 2;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t p_l = __riscv_vle32_v_i32m1(&prev_row[c - 1], vl);
                vint32m1_t p_m = __riscv_vle32_v_i32m1(&prev_row[c], vl);
                vint32m1_t p_r = __riscv_vle32_v_i32m1(&prev_row[c + 1], vl);

                vint32m1_t c_l = __riscv_vle32_v_i32m1(&curr_row[c - 1], vl);
                vint32m1_t c_m = __riscv_vle32_v_i32m1(&curr_row[c], vl);
                vint32m1_t c_r = __riscv_vle32_v_i32m1(&curr_row[c + 1], vl);

                vint32m1_t n_l = __riscv_vle32_v_i32m1(&next_row[c - 1], vl);
                vint32m1_t n_m = __riscv_vle32_v_i32m1(&next_row[c], vl);
                vint32m1_t n_r = __riscv_vle32_v_i32m1(&next_row[c + 1], vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(p_l, p_m, vl);
                s = __riscv_vadd_vv_i32m1(s, p_r, vl);
                s = __riscv_vadd_vv_i32m1(s, c_l, vl);
                s = __riscv_vadd_vv_i32m1(s, c_m, vl);
                s = __riscv_vadd_vv_i32m1(s, c_r, vl);
                s = __riscv_vadd_vv_i32m1(s, n_l, vl);
                s = __riscv_vadd_vv_i32m1(s, n_m, vl);
                s = __riscv_vadd_vv_i32m1(s, n_r, vl);

                __riscv_vse32_v_i32m1(&neighbor_sum[r][c], s, vl);

                c += (int)vl;
                remaining -= (int)vl;
            }
        }

        int last = cols - 1;
        neighbor_sum[r][last] =
            prev_row[last - 1] + prev_row[last] +
            curr_row[last - 1] + curr_row[last] +
            next_row[last - 1] + next_row[last];
    }

    return prime_like_count;
}
