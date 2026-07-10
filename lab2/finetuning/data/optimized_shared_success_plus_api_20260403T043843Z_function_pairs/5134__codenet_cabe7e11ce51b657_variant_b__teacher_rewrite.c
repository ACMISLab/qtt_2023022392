/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5134
 * Dataset record id: teacher::codenet_cabe7e11ce51b657_variant_b::grounded_direct_v1
 * sample_id: codenet_cabe7e11ce51b657_variant_b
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
void neighborhood_prime_factor_score(const int *matrix, int rows, int cols, int *score) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    long long n = matrix[rr * cols + cc];
                    if (n < 0) n = -n;

                    int factors = 0;
                    while (n > 0 && (n % 2LL) == 0) {
                        n /= 2LL;
                        ++factors;
                    }

                    for (long long p = 3; p * p <= n; p += 2) {
                        while ((n % p) == 0) {
                            n /= p;
                            ++factors;
                        }
                    }

                    if (n > 1) ++factors;
                    sum += factors;
                }
            }

            score[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_prime_factor_score(const int *matrix, int rows, int cols, int *score)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    size_t total = (size_t)rows * (size_t)cols;
    int32_t factor_map[total];
    const int32_t *mat = (const int32_t *)matrix;
    int32_t *out = (int32_t *)score;

    for (size_t idx = 0; idx < total; ++idx) {
        long long n = (long long)mat[idx];
        if (n < 0) {
            n = -n;
        }

        int factors = 0;
        unsigned long long un = (unsigned long long)n;
        if (un != 0ULL) {
            int twos = __builtin_ctzll(un);
            factors += twos;
            un >>= (unsigned)twos;

            for (unsigned long long p = 3ULL; p * p <= un; p += 2ULL) {
                while ((un % p) == 0ULL) {
                    un /= p;
                    ++factors;
                }
            }
            if (un > 1ULL) {
                ++factors;
            }
        }
        factor_map[idx] = factors;
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        {
            int sum = 0;
            int c0 = 0;
            int c1 = (cols > 1) ? 1 : 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int rr_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += factor_map[rr_base + cc];
                }
            }
            out[row_base] = sum;
        }

        int c = 1;
        while (c + 1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r0; rr <= r1; ++rr) {
                const int32_t *fp = factor_map + (ptrdiff_t)rr * (ptrdiff_t)cols + c;
                vint32m1_t vleft = __riscv_vle32_v_i32m1(fp - 1, vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1(fp, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(fp + 1, vl);
                vint32m1_t row_sum = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                row_sum = __riscv_vadd_vv_i32m1(row_sum, vright, vl);
                acc = __riscv_vadd_vv_i32m1(acc, row_sum, vl);
            }

            __riscv_vse32_v_i32m1(out + row_base + c, acc, vl);
            c += (int)vl;
        }

        if (cols > 1) {
            int sum = 0;
            int c0 = cols - 2;
            int c1 = cols - 1;
            for (int rr = r0; rr <= r1; ++rr) {
                int rr_base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += factor_map[rr_base + cc];
                }
            }
            out[row_base + cols - 1] = sum;
        }
    }
}
