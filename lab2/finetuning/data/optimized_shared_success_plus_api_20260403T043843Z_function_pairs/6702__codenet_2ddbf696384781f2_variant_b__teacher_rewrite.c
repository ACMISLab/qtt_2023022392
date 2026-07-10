/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6702
 * Dataset record id: teacher::codenet_2ddbf696384781f2_variant_b::grounded_direct_v1
 * sample_id: codenet_2ddbf696384781f2_variant_b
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
void prime_density_blocked(const int *matrix, int rows, int cols, int max_value,
                           unsigned char *is_prime, int *prime_prefix, int *out)
{
    if (!matrix || !is_prime || !prime_prefix || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
        prime_prefix[i] = 0;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
        prime_prefix[1] = 0;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (is_prime[i]) {
            prime_prefix[i] = prime_prefix[i - 1] + 1;
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        } else {
            prime_prefix[i] = prime_prefix[i - 1];
        }
    }

    for (int br = 0; br < rows; br += 4) {
        int r_end = br + 4 < rows ? br + 4 : rows;
        for (int bc = 0; bc < cols; bc += 4) {
            int c_end = bc + 4 < cols ? bc + 4 : cols;
            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int r0 = r > 0 ? r - 1 : r;
                    int r1 = r + 1 < rows ? r + 1 : r;
                    int c0 = c > 0 ? c - 1 : c;
                    int c1 = c + 1 < cols ? c + 1 : c;
                    int acc = 0;

                    for (int rr = r0; rr <= r1; ++rr) {
                        int base = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            long long v = matrix[base + cc];
                            if (v < 0) {
                                v = -v;
                            }
                            if (v > max_value) {
                                v = max_value;
                            }
                            acc += prime_prefix[(int)v];
                        }
                    }
                    out[r * cols + c] = acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_density_blocked(const int *matrix, int rows, int cols, int max_value, unsigned char *is_prime, int *prime_prefix, int *out)
{
    if (!matrix || !is_prime || !prime_prefix || !out || rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        is_prime[i] = 1;
        prime_prefix[i] = 0;
    }
    is_prime[0] = 0;
    if (max_value >= 1) {
        is_prime[1] = 0;
        prime_prefix[1] = 0;
    }

    for (int i = 2; i <= max_value; ++i) {
        if (is_prime[i]) {
            prime_prefix[i] = prime_prefix[i - 1] + 1;
            for (int j = i + i; j <= max_value; j += i) {
                is_prime[j] = 0;
            }
        } else {
            prime_prefix[i] = prime_prefix[i - 1];
        }
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int r0 = r > 0 ? r - 1 : r;
                int r1 = r + 1 < rows ? r + 1 : r;
                int c0 = c > 0 ? c - 1 : c;
                int c1 = c + 1 < cols ? c + 1 : c;
                int acc = 0;

                for (int rr = r0; rr <= r1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        long long v = matrix[base + cc];
                        if (v < 0) {
                            v = -v;
                        }
                        if (v > max_value) {
                            v = max_value;
                        }
                        acc += prime_prefix[(int)v];
                    }
                }
                out[r * cols + c] = acc;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int c0 = c > 0 ? c - 1 : c;
        int c1 = c + 1 < cols ? c + 1 : c;
        int acc = 0;
        for (int rr = 0; rr <= 1; ++rr) {
            int base = rr * cols;
            for (int cc = c0; cc <= c1; ++cc) {
                long long v = matrix[base + cc];
                if (v < 0) {
                    v = -v;
                }
                if (v > max_value) {
                    v = max_value;
                }
                acc += prime_prefix[(int)v];
            }
        }
        out[c] = acc;
    }

    int bottom_row = rows - 1;
    for (int c = 0; c < cols; ++c) {
        int c0 = c > 0 ? c - 1 : c;
        int c1 = c + 1 < cols ? c + 1 : c;
        int acc = 0;
        for (int rr = rows - 2; rr <= rows - 1; ++rr) {
            int base = rr * cols;
            for (int cc = c0; cc <= c1; ++cc) {
                long long v = matrix[base + cc];
                if (v < 0) {
                    v = -v;
                }
                if (v > max_value) {
                    v = max_value;
                }
                acc += prime_prefix[(int)v];
            }
        }
        out[bottom_row * cols + c] = acc;
    }

    int row_prev_buf[cols];
    int row_curr_buf[cols];
    int row_next_buf[cols];
    int *row_prev = row_prev_buf;
    int *row_curr = row_curr_buf;
    int *row_next = row_next_buf;

    {
        const int *src = matrix;
        for (int c = 0; c < cols; ++c) {
            long long v = src[c];
            if (v < 0) {
                v = -v;
            }
            if (v > max_value) {
                v = max_value;
            }
            row_prev[c] = prime_prefix[(int)v];
        }
    }
    {
        const int *src = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            long long v = src[c];
            if (v < 0) {
                v = -v;
            }
            if (v > max_value) {
                v = max_value;
            }
            row_curr[c] = prime_prefix[(int)v];
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *src_next = matrix + (r + 1) * cols;
        for (int c = 0; c < cols; ++c) {
            long long v = src_next[c];
            if (v < 0) {
                v = -v;
            }
            if (v > max_value) {
                v = max_value;
            }
            row_next[c] = prime_prefix[(int)v];
        }

        int out_base = r * cols;
        out[out_base] =
            row_prev[0] + row_prev[1] +
            row_curr[0] + row_curr[1] +
            row_next[0] + row_next[1];

        out[out_base + cols - 1] =
            row_prev[cols - 2] + row_prev[cols - 1] +
            row_curr[cols - 2] + row_curr[cols - 1] +
            row_next[cols - 2] + row_next[cols - 1];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t sum = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c - 1), vl);
            vint32m1_t v;

            v = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c + 1), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);

            v = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + c - 1), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + c), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row_curr + c + 1), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);

            v = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c - 1), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);
            v = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c + 1), vl);
            sum = __riscv_vadd_vv_i32m1(sum, v, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out + out_base + c), sum, vl);
            c += (int)vl;
        }

        int *tmp = row_prev;
        row_prev = row_curr;
        row_curr = row_next;
        row_next = tmp;
    }
}
