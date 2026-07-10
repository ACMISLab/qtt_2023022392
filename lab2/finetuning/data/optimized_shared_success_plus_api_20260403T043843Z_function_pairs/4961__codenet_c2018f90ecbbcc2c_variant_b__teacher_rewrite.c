/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4961
 * Dataset record id: teacher::codenet_c2018f90ecbbcc2c_variant_b::grounded_direct_v1
 * sample_id: codenet_c2018f90ecbbcc2c_variant_b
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
void accumulate_prime_neighbors_3x3(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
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
                    long long n = (long long)v;
                    if (n < 0) {
                        n = -n;
                    }

                    int is_prime = (n >= 2);
                    for (long long d = 2; is_prime && d * d <= n; ++d) {
                        if (n % d == 0) {
                            is_prime = 0;
                        }
                    }

                    if (is_prime) {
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
void accumulate_prime_neighbors_3x3(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int row_buf0[cols];
    int row_buf1[cols];
    int row_buf2[cols];
    int *prev = row_buf0;
    int *curr = row_buf1;
    int *next = row_buf2;

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prev + c), vzero, vl);
        c += (int)vl;
    }

    {
        const int *s = src;
        for (int c = 0; c < cols; ++c) {
            int v = s[c];
            long long n = (long long)v;
            if (n < 0) {
                n = -n;
            }
            int is_prime = (n >= 2);
            for (long long d = 2; is_prime && d * d <= n; ++d) {
                if (n % d == 0) {
                    is_prime = 0;
                }
            }
            curr[c] = is_prime ? v : 0;
        }
    }

    if (rows > 1) {
        const int *s = src + cols;
        for (int c = 0; c < cols; ++c) {
            int v = s[c];
            long long n = (long long)v;
            if (n < 0) {
                n = -n;
            }
            int is_prime = (n >= 2);
            for (long long d = 2; is_prime && d * d <= n; ++d) {
                if (n % d == 0) {
                    is_prime = 0;
                }
            }
            next[c] = is_prime ? v : 0;
        }
    } else {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next + c), vzero, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *dst_row = dst + r * cols;

        int sum0 = prev[0] + curr[0] + next[0];
        if (cols > 1) {
            sum0 += prev[1] + curr[1] + next[1];
        }
        dst_row[0] = sum0;

        if (cols > 2) {
            for (int c = 1; c < cols - 1; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c - 1), vl);
                vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl);
                vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(prev + c + 1), vl);

                vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(curr + c - 1), vl);
                vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(curr + c), vl);
                vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(curr + c + 1), vl);

                vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(next + c - 1), vl);
                vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(next + c), vl);
                vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(next + c + 1), vl);

                vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, c2, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
                sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

                __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), sum, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int last = cols - 1;
            int sum_last = prev[last] + curr[last] + next[last];
            sum_last += prev[last - 1] + curr[last - 1] + next[last - 1];
            dst_row[last] = sum_last;
        }

        if (r + 1 < rows) {
            int *tmp = prev;
            prev = curr;
            curr = next;
            next = tmp;

            if (r + 2 < rows) {
                const int *s = src + (r + 2) * cols;
                for (int c = 0; c < cols; ++c) {
                    int v = s[c];
                    long long n = (long long)v;
                    if (n < 0) {
                        n = -n;
                    }
                    int is_prime = (n >= 2);
                    for (long long d = 2; is_prime && d * d <= n; ++d) {
                        if (n % d == 0) {
                            is_prime = 0;
                        }
                    }
                    next[c] = is_prime ? v : 0;
                }
            } else {
                for (int c = 0; c < cols; ) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vse32_v_i32m1((int32_t *)(next + c), vzero, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
