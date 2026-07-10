/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6310
 * Dataset record id: teacher::codenet_2eb9bcc228cdfa60_variant_b::skeleton_first_v1
 * sample_id: codenet_2eb9bcc228cdfa60_variant_b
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
int fill_block_prime_density(const int *matrix, int rows, int cols, int block_rows, int block_cols, int *out_density) {
    if (!matrix || !out_density || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0;
    }

    int total_primes = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_prime_count = 0;

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int value = matrix[base + c];
                    int is_prime = 0;

                    if (value == 2 || value == 3) {
                        is_prime = 1;
                    } else if (value > 3 && (value % 2) != 0) {
                        is_prime = 1;
                        for (int d = 3; d <= value / d; d += 2) {
                            if (value % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    if (is_prime) {
                        ++block_prime_count;
                    }
                }
            }

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    out_density[base + c] = block_prime_count;
                }
            }

            total_primes += block_prime_count;
        }
    }

    return total_primes;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_block_prime_density(const int *matrix, int rows, int cols, int block_rows,
                            int block_cols, int *out_density)
{
    if (!matrix || !out_density || rows <= 0 || cols <= 0 || block_rows <= 0 ||
        block_cols <= 0) {
        return 0;
    }

    int total_primes = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_prime_count = 0;

            for (int r = br; r < r_end; ++r) {
                int base = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int value = matrix[base + c];
                    int is_prime = 0;

                    if (value == 2 || value == 3) {
                        is_prime = 1;
                    } else if (value > 3 && (value & 1) != 0) {
                        is_prime = 1;
                        for (int d = 3; d <= value / d; d += 2) {
                            if (value % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                    }

                    if (is_prime) {
                        ++block_prime_count;
                    }
                }
            }

            int width = c_end - bc;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)width);
            vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(block_prime_count, vlmax);

            for (int r = br; r < r_end; ++r) {
                int *outp = out_density + r * cols + bc;
                for (int off = 0; off < width;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(width - off));
                    __riscv_vse32_v_i32m1(outp + off, vcnt, vl);
                    off += (int)vl;
                }
            }

            total_primes += block_prime_count;
        }
    }

    return total_primes;
}
