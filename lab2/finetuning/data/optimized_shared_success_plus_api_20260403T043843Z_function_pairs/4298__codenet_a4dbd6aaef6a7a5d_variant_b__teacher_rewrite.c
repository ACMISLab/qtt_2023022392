/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4298
 * Dataset record id: teacher::codenet_a4dbd6aaef6a7a5d_variant_b::grounded_direct_v1
 * sample_id: codenet_a4dbd6aaef6a7a5d_variant_b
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
void block_prime_exponent_histogram(const int *matrix, int rows, int cols, int stride, unsigned long long *hist, int hist_len) {
    int h = 0;
    while (h < hist_len) {
        hist[h] = 0ULL;
        h++;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                const int *row_ptr = matrix + (long long)r * stride;
                int c = bc;
                while (c < c_end) {
                    long long x = (long long)row_ptr[c];
                    if (x < 0) {
                        x = -x;
                    }

                    if (x >= 2) {
                        while ((x & 1LL) == 0) {
                            if (hist_len > 0) {
                                hist[0] += 1ULL;
                            }
                            x >>= 1;
                        }

                        long long d = 3;
                        while (d <= x / d) {
                            while ((x % d) == 0) {
                                if (hist_len > 1) {
                                    int idx = 1 + (int)(d % (hist_len - 1));
                                    hist[idx] += 1ULL;
                                }
                                x /= d;
                            }
                            d += 2;
                        }

                        if (x > 1 && hist_len > 1) {
                            int idx = 1 + (int)(x % (hist_len - 1));
                            hist[idx] += 1ULL;
                        }
                    }

                    c++;
                }
                r++;
            }

            bc += 4;
        }

        br += 2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_prime_exponent_histogram(const int *matrix,
                                    int rows,
                                    int cols,
                                    int stride,
                                    unsigned long long *hist,
                                    int hist_len) {
    int h = 0;
    while (h < hist_len) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(hist_len - h));
        vuint64m1_t vz = __riscv_vmv_v_x_u64m1(0ULL, vl);
        __riscv_vse64_v_u64m1((uint64_t *)(hist + h), vz, vl);
        h += (int)vl;
    }

    int br = 0;
    while (br < rows) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + 4;
            if (c_end > cols) {
                c_end = cols;
            }

            int r = br;
            while (r < r_end) {
                const int *row_ptr = matrix + (long long)r * stride;
                int c = bc;
                while (c < c_end) {
                    long long x = (long long)row_ptr[c];
                    if (x < 0) {
                        x = -x;
                    }

                    if (x >= 2) {
                        while ((x & 1LL) == 0) {
                            if (hist_len > 0) {
                                hist[0] += 1ULL;
                            }
                            x >>= 1;
                        }

                        long long d = 3;
                        while (d <= x / d) {
                            while ((x % d) == 0) {
                                if (hist_len > 1) {
                                    int idx = 1 + (int)(d % (hist_len - 1));
                                    hist[idx] += 1ULL;
                                }
                                x /= d;
                            }
                            d += 2;
                        }

                        if (x > 1 && hist_len > 1) {
                            int idx = 1 + (int)(x % (hist_len - 1));
                            hist[idx] += 1ULL;
                        }
                    }

                    c++;
                }
                r++;
            }

            bc += 4;
        }

        br += 2;
    }
}
