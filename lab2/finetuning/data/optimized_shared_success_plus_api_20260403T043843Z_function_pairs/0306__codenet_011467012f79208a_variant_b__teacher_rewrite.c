/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0306
 * Dataset record id: teacher::codenet_011467012f79208a_variant_b::grounded_direct_v1
 * sample_id: codenet_011467012f79208a_variant_b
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
long long compute_block_radix_neighborhood_score(int rows, int cols, const int matrix[rows][cols], int base)
{
    if (rows < 2 || cols < 2 || base < 2) {
        return 0;
    }

    long long total = 0;

    for (int br = 0; br + 1 < rows; br += 2) {
        for (int bc = 0; bc + 1 < cols; bc += 2) {
            long long code = 0;
            long long mul = 1;

            for (int r = br + 1; r >= br; --r) {
                for (int c = bc + 1; c >= bc; --c) {
                    int digit = matrix[r][c];
                    if (digit < 0) {
                        digit = -digit;
                    }
                    digit %= base;
                    code += (long long)digit * mul;
                    mul *= base;
                }
            }

            long long ring_sum = 0;
            for (int r = br; r <= br + 1; ++r) {
                for (int c = bc; c <= bc + 1; ++c) {
                    if (r > 0) {
                        ring_sum += matrix[r - 1][c];
                    }
                    if (r + 1 < rows) {
                        ring_sum += matrix[r + 1][c];
                    }
                    if (c > 0) {
                        ring_sum += matrix[r][c - 1];
                    }
                    if (c + 1 < cols) {
                        ring_sum += matrix[r][c + 1];
                    }
                }
            }

            total += code * ring_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compute_block_radix_neighborhood_score(int rows, int cols, const int matrix[rows][cols], int base)
{
    if (rows < 2 || cols < 2 || base < 2) {
        return 0;
    }

    long long total = 0;

    for (int br = 0; br + 1 < rows; br += 2) {
        for (int bc = 0; bc + 1 < cols; bc += 2) {
            long long code = 0;
            long long mul = 1;

            for (int r = br + 1; r >= br; --r) {
                for (int c = bc + 1; c >= bc; --c) {
                    int digit = matrix[r][c];
                    if (digit < 0) {
                        digit = -digit;
                    }
                    digit %= base;
                    code += (long long)digit * mul;
                    mul *= base;
                }
            }

            int64_t neighbor_vals[16];
            size_t n = 0;

            for (int r = br; r <= br + 1; ++r) {
                for (int c = bc; c <= bc + 1; ++c) {
                    if (r > 0) {
                        neighbor_vals[n++] = (int64_t)matrix[r - 1][c];
                    }
                    if (r + 1 < rows) {
                        neighbor_vals[n++] = (int64_t)matrix[r + 1][c];
                    }
                    if (c > 0) {
                        neighbor_vals[n++] = (int64_t)matrix[r][c - 1];
                    }
                    if (c + 1 < cols) {
                        neighbor_vals[n++] = (int64_t)matrix[r][c + 1];
                    }
                }
            }

            long long ring_sum = 0;
            for (size_t idx = 0; idx < n;) {
                size_t vl = __riscv_vsetvl_e64m1(n - idx);
                vint64m1_t v = __riscv_vle64_v_i64m1(&neighbor_vals[idx], vl);
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                vint64m1_t red = __riscv_vredsum_vs_i64m1_i64m1(v, vzero, vl);
                int64_t tmp = 0;
                __riscv_vse64_v_i64m1(&tmp, red, 1);
                ring_sum += (long long)tmp;
                idx += vl;
            }

            total += code * ring_sum;
        }
    }

    return total;
}
