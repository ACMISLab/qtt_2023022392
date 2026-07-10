/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4633
 * Dataset record id: teacher::codenet_b32ed309d2501c92_variant_b::grounded_direct_v1
 * sample_id: codenet_b32ed309d2501c92_variant_b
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
void sieve_guided_matrix_filter(const int *input, int rows, int cols, int limit, int *output, unsigned char *is_prime)
{
    if (input == 0 || output == 0 || is_prime == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (limit < 2) {
        int total = rows * cols;
        for (int i = 0; i < total; ++i) {
            output[i] = 0;
        }
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; (long long)i * (long long)i <= (long long)limit; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            long long v = input[idx];
            if (v < 0) {
                v = -v;
            }
            int mapped = (int)(v % ((long long)limit + 1LL));

            if (is_prime[mapped]) {
                int sum3x3 = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum3x3 += input[row_base + cc];
                    }
                }
                output[idx] = sum3x3;
            } else {
                int block_r0 = (r / 2) * 2;
                int block_c0 = (c / 2) * 2;
                int sum2x2 = 0;
                for (int br = block_r0; br < block_r0 + 2 && br < rows; ++br) {
                    int row_base = br * cols;
                    for (int bc = block_c0; bc < block_c0 + 2 && bc < cols; ++bc) {
                        sum2x2 += input[row_base + bc];
                    }
                }
                output[idx] = sum2x2;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_guided_matrix_filter(const int *input, int rows, int cols, int limit, int *output, unsigned char *is_prime)
{
    if (input == 0 || output == 0 || is_prime == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (limit < 2) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(output + i, vz, vl);
            i += (int)vl;
        }
        return;
    }

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int i = 2; (long long)i * (long long)i <= (long long)limit; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j <= limit; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    const int tiny = (rows <= 2 || cols <= 2);

    for (int r = 0; r < rows; ++r) {
        if (tiny || r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int sum3x3 = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    int row_base = rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum3x3 += input[row_base + cc];
                    }
                }
                output[r * cols + c] = sum3x3;
            }
            continue;
        }

        {
            int c = 0;
            int sum3x3 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum3x3 += input[row_base + cc];
                }
            }
            output[r * cols + c] = sum3x3;
        }

        int c = 1;
        while (c <= cols - 2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *r0m1 = input + (r - 1) * cols + (c - 1);
            const int *r00 = input + (r - 1) * cols + c;
            const int *r0p1 = input + (r - 1) * cols + (c + 1);

            const int *r1m1 = input + r * cols + (c - 1);
            const int *r10 = input + r * cols + c;
            const int *r1p1 = input + r * cols + (c + 1);

            const int *r2m1 = input + (r + 1) * cols + (c - 1);
            const int *r20 = input + (r + 1) * cols + c;
            const int *r2p1 = input + (r + 1) * cols + (c + 1);

            vint32m1_t v00 = __riscv_vle32_v_i32m1(r0m1, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(r00, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(r0p1, vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(r1m1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(r10, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(r1p1, vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(r2m1, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(r20, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(r2p1, vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v02, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, v12, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(v20, v21, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, v22, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, s2, vl);

            __riscv_vse32_v_i32m1(output + r * cols + c, sum, vl);
            c += (int)vl;
        }

        {
            int cc = cols - 1;
            int sum3x3 = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int ccc = cc + dc;
                    if (ccc < 0 || ccc >= cols) {
                        continue;
                    }
                    sum3x3 += input[row_base + ccc];
                }
            }
            output[r * cols + cc] = sum3x3;
        }
    }

    const long long limit1 = (long long)limit + 1LL;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            long long v = input[idx];
            if (v < 0) {
                v = -v;
            }
            int mapped = (int)(v % limit1);

            if (!is_prime[mapped]) {
                int block_r0 = (r / 2) * 2;
                int block_c0 = (c / 2) * 2;
                int sum2x2 = 0;
                for (int br = block_r0; br < block_r0 + 2 && br < rows; ++br) {
                    int row_base = br * cols;
                    for (int bc = block_c0; bc < block_c0 + 2 && bc < cols; ++bc) {
                        sum2x2 += input[row_base + bc];
                    }
                }
                output[idx] = sum2x2;
            }
        }
    }
}
