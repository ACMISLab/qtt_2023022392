/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5094
 * Dataset record id: teacher::codenet_c7bf80d76e49b94f_variant_b::grounded_direct_v1
 * sample_id: codenet_c7bf80d76e49b94f_variant_b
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
int build_prime_neighborhood_matrix(const int *src, int rows, int cols, int n, int *is_prime, int *primes, int *dst)
{
    if (!src || !is_prime || !primes || !dst || rows <= 0 || cols <= 0 || n < 0) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    if (n >= 1) {
        is_prime[1] = 0;
    }

    int p = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            primes[p++] = i;
            int start = (i <= n / i) ? (i * i) : (i + i);
            for (int j = start; j <= n; j += i) {
                is_prime[j] = 0;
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
                const int *row_ptr = src + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = row_ptr[cc];
                    if (v >= 0 && v <= n && is_prime[v]) {
                        sum += v;
                    }
                }
            }

            dst[r * cols + c] = sum;
        }
    }

    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_neighborhood_matrix(const int *src, int rows, int cols, int n, int *is_prime, int *primes, int *dst)
{
    if (!src || !is_prime || !primes || !dst || rows <= 0 || cols <= 0 || n < 0) {
        return 0;
    }

    int i = 0;
    while (i <= n) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n + 1 - i));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(is_prime + i, ones, vl);
        i += (int)vl;
    }
    is_prime[0] = 0;
    if (n >= 1) {
        is_prime[1] = 0;
    }

    int p = 0;
    for (int x = 2; x <= n; ++x) {
        if (is_prime[x]) {
            primes[p++] = x;
            int start = (x <= n / x) ? (x * x) : (x + x);
            ptrdiff_t byte_stride = (ptrdiff_t)x * (ptrdiff_t)sizeof(int);
            for (int j = start; j <= n;) {
                int remaining = (n - j) / x + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                __riscv_vsse32_v_i32m1(is_prime + j, byte_stride, __riscv_vmv_v_x_i32m1(0, vl), vl);
                j += (int)vl * x;
            }
        }
    }

    int f_row[cols];
    int h_prev_buf[cols];
    int h_curr_buf[cols];
    int h_next_buf[cols];
    int *h_prev = h_prev_buf;
    int *h_curr = h_curr_buf;
    int *h_next = h_next_buf;

    const int *src_row = src;
    for (int c = 0; c < cols; ++c) {
        int v = src_row[c];
        f_row[c] = (v >= 0 && v <= n && is_prime[v]) ? v : 0;
    }
    if (cols == 1) {
        h_prev[0] = f_row[0];
    } else {
        h_prev[0] = f_row[0] + f_row[1];
        int c = 1;
        while (c < cols - 1) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));
            vint32m1_t v_left = __riscv_vle32_v_i32m1(f_row + c - 1, vl);
            vint32m1_t v_mid = __riscv_vle32_v_i32m1(f_row + c, vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1(f_row + c + 1, vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_left, v_mid, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
            __riscv_vse32_v_i32m1(h_prev + c, v_sum, vl);
            c += (int)vl;
        }
        h_prev[cols - 1] = f_row[cols - 2] + f_row[cols - 1];
    }

    if (rows == 1) {
        int c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(h_prev + c, vl);
            __riscv_vse32_v_i32m1(dst + c, v, vl);
            c += (int)vl;
        }
        return p;
    }

    src_row = src + cols;
    for (int c = 0; c < cols; ++c) {
        int v = src_row[c];
        f_row[c] = (v >= 0 && v <= n && is_prime[v]) ? v : 0;
    }
    if (cols == 1) {
        h_curr[0] = f_row[0];
    } else {
        h_curr[0] = f_row[0] + f_row[1];
        int c = 1;
        while (c < cols - 1) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));
            vint32m1_t v_left = __riscv_vle32_v_i32m1(f_row + c - 1, vl);
            vint32m1_t v_mid = __riscv_vle32_v_i32m1(f_row + c, vl);
            vint32m1_t v_right = __riscv_vle32_v_i32m1(f_row + c + 1, vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_left, v_mid, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
            __riscv_vse32_v_i32m1(h_curr + c, v_sum, vl);
            c += (int)vl;
        }
        h_curr[cols - 1] = f_row[cols - 2] + f_row[cols - 1];
    }

    {
        int c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t v0 = __riscv_vle32_v_i32m1(h_prev + c, vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(h_curr + c, vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v0, v1, vl);
            __riscv_vse32_v_i32m1(dst + c, v_sum, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        src_row = src + (r + 1) * cols;
        for (int c = 0; c < cols; ++c) {
            int v = src_row[c];
            f_row[c] = (v >= 0 && v <= n && is_prime[v]) ? v : 0;
        }

        if (cols == 1) {
            h_next[0] = f_row[0];
        } else {
            h_next[0] = f_row[0] + f_row[1];
            int c = 1;
            while (c < cols - 1) {
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - 1 - c));
                vint32m1_t v_left = __riscv_vle32_v_i32m1(f_row + c - 1, vl);
                vint32m1_t v_mid = __riscv_vle32_v_i32m1(f_row + c, vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1(f_row + c + 1, vl);
                vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_left, v_mid, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);
                __riscv_vse32_v_i32m1(h_next + c, v_sum, vl);
                c += (int)vl;
            }
            h_next[cols - 1] = f_row[cols - 2] + f_row[cols - 1];
        }

        int *dst_row = dst + r * cols;
        int c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t v0 = __riscv_vle32_v_i32m1(h_prev + c, vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(h_curr + c, vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1(h_next + c, vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v0, v1, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v2, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v_sum, vl);
            c += (int)vl;
        }

        int *tmp = h_prev;
        h_prev = h_curr;
        h_curr = h_next;
        h_next = tmp;
    }

    {
        int *dst_row = dst + (rows - 1) * cols;
        int c = 0;
        while (c < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - c));
            vint32m1_t v0 = __riscv_vle32_v_i32m1(h_prev + c, vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1(h_curr + c, vl);
            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v0, v1, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v_sum, vl);
            c += (int)vl;
        }
    }

    return p;
}
