/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3503
 * Dataset record id: teacher::codenet_85b00dabbf1ef144_variant_b::grounded_direct_v1
 * sample_id: codenet_85b00dabbf1ef144_variant_b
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
void build_prime_density_map(const int *matrix, int rows, int cols, unsigned char *prime_mask, int *density_map) {
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int value = matrix[idx];
            int is_prime = 1;

            if (value < 2) {
                is_prime = 0;
            } else {
                for (int d = 2; d * d <= value; ++d) {
                    if (value % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            prime_mask[idx] = (unsigned char)is_prime;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += prime_mask[base + cc];
                }
            }

            density_map[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_density_map(const int *matrix, int rows, int cols, unsigned char *prime_mask, int *density_map)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    int prime_flags[total];

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int value = matrix[idx];
            int is_prime = 1;

            if (value < 2) {
                is_prime = 0;
            } else {
                for (int d = 2; d * d <= value; ++d) {
                    if (value % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            prime_mask[idx] = (unsigned char)is_prime;
            prime_flags[idx] = is_prime;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int out_base = r * cols;

        if (cols == 1) {
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                sum += prime_flags[rr * cols];
            }
            density_map[out_base] = sum;
            continue;
        }

        {
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                sum += prime_flags[base];
                sum += prime_flags[base + 1];
            }
            density_map[out_base] = sum;
        }

        if (cols > 2) {
            int c = 1;
            int limit = cols - 1;
            while (c < limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));
                vint32m1_t v_sum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int rr = r0; rr <= r1; ++rr) {
                    const int *row_ptr = prime_flags + rr * cols + c;
                    vint32m1_t v_l = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr - 1), vl);
                    vint32m1_t v_m = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr), vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + 1), vl);
                    vint32m1_t v_row = __riscv_vadd_vv_i32m1(v_l, v_m, vl);
                    v_row = __riscv_vadd_vv_i32m1(v_row, v_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, v_row, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(density_map + out_base + c), v_sum, vl);
                c += (int)vl;
            }
        }

        {
            int c = cols - 1;
            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                sum += prime_flags[base + c - 1];
                sum += prime_flags[base + c];
            }
            density_map[out_base + c] = sum;
        }
    }
}
