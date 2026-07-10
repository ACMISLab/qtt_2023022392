/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2396
 * Dataset record id: teacher::codenet_56e63fb014571f26_variant_b::grounded_direct_v1
 * sample_id: codenet_56e63fb014571f26_variant_b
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
void prime_neighborhood_matrix_sum(const int *matrix, int rows, int cols, int limit, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (limit < 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                out[r * cols + c] = 0;
            }
        }
        return;
    }

    unsigned char is_prime[limit + 1];
    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i <= limit / i; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int v = matrix[nr * cols + nc];
                    if (v >= 2 && v <= limit && is_prime[v]) {
                        sum += v;
                    }
                }
            }
            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_neighborhood_matrix_sum(const int *matrix, int rows, int cols, int limit, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (limit < 2) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(out + i, vz, vl);
            i += (int)vl;
        }
        return;
    }

    unsigned char is_prime[(size_t)limit + 1];
    {
        size_t total = (size_t)limit + 1;
        size_t i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e8m1(total - i);
            vuint8m1_t ones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(is_prime + i), ones, vl);
            i += vl;
        }
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; i <= limit / i; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *prev = buf0;
    int *curr = buf1;
    int *next = buf2;

    for (int c = 0; c < cols; ++c) {
        int v = matrix[c];
        prev[c] = (v >= 2 && v <= limit && is_prime[v]) ? v : 0;
    }

    if (rows == 1) {
        for (int c = 0; c < cols; ++c) {
            int sum = prev[c];
            if (c > 0) sum += prev[c - 1];
            if (c + 1 < cols) sum += prev[c + 1];
            out[c] = sum;
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[cols + c];
        curr[c] = (v >= 2 && v <= limit && is_prime[v]) ? v : 0;
    }

    for (int c = 0; c < cols; ++c) {
        int sum = prev[c] + curr[c];
        if (c > 0) sum += prev[c - 1] + curr[c - 1];
        if (c + 1 < cols) sum += prev[c + 1] + curr[c + 1];
        out[c] = sum;
    }

    if (rows == 2) {
        int base = cols;
        for (int c = 0; c < cols; ++c) {
            int sum = curr[c] + prev[c];
            if (c > 0) sum += curr[c - 1] + prev[c - 1];
            if (c + 1 < cols) sum += curr[c + 1] + prev[c + 1];
            out[base + c] = sum;
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        int v = matrix[2 * cols + c];
        next[c] = (v >= 2 && v <= limit && is_prime[v]) ? v : 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        int out_base = r * cols;

        int left_sum = prev[0] + curr[0] + next[0];
        if (cols > 1) left_sum += prev[1] + curr[1] + next[1];
        out[out_base] = left_sum;

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                const int *p_prev = prev + (c - 1);
                const int *p_curr = curr + (c - 1);
                const int *p_next = next + (c - 1);

                vint32m1_t a0 = __riscv_vle32_v_i32m1(p_prev, vl);
                vint32m1_t a1 = __riscv_vle32_v_i32m1(p_prev + 1, vl);
                vint32m1_t a2 = __riscv_vle32_v_i32m1(p_prev + 2, vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(p_curr, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(p_curr + 1, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(p_curr + 2, vl);

                vint32m1_t d0 = __riscv_vle32_v_i32m1(p_next, vl);
                vint32m1_t d1 = __riscv_vle32_v_i32m1(p_next + 1, vl);
                vint32m1_t d2 = __riscv_vle32_v_i32m1(p_next + 2, vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(a0, a1, vl);
                s = __riscv_vadd_vv_i32m1(s, a2, vl);
                s = __riscv_vadd_vv_i32m1(s, b0, vl);
                s = __riscv_vadd_vv_i32m1(s, b1, vl);
                s = __riscv_vadd_vv_i32m1(s, b2, vl);
                s = __riscv_vadd_vv_i32m1(s, d0, vl);
                s = __riscv_vadd_vv_i32m1(s, d1, vl);
                s = __riscv_vadd_vv_i32m1(s, d2, vl);

                __riscv_vse32_v_i32m1(out + out_base + c, s, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int k = cols - 1;
            int right_sum = prev[k] + curr[k] + next[k] + prev[k - 1] + curr[k - 1] + next[k - 1];
            out[out_base + k] = right_sum;
        }

        if (r < rows - 2) {
            int *tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;

            int load_row = r + 2;
            const int *src = matrix + load_row * cols;
            for (int c = 0; c < cols; ++c) {
                int v = src[c];
                next[c] = (v >= 2 && v <= limit && is_prime[v]) ? v : 0;
            }
        }
    }

    int last_base = (rows - 1) * cols;
    for (int c = 0; c < cols; ++c) {
        int sum = next[c] + curr[c];
        if (c > 0) sum += next[c - 1] + curr[c - 1];
        if (c + 1 < cols) sum += next[c + 1] + curr[c + 1];
        out[last_base + c] = sum;
    }
}
