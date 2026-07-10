/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7227
 * Dataset record id: teacher::codenet_0ac219dc86fb4827_variant_b::grounded_direct_v1
 * sample_id: codenet_0ac219dc86fb4827_variant_b
 * split: test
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
int build_prime_tiled_accumulator(const int *src, int rows, int cols, int n,
                                  unsigned char *is_prime, int *primes, int *dst)
{
    if (!src || !is_prime || !primes || !dst || rows <= 0 || cols <= 0 || n < 0) {
        return 0;
    }

    int cells = rows * cols;
    for (int i = 0; i < cells; ++i) {
        dst[i] = 0;
    }

    if (n < 2) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    int prime_count = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            primes[prime_count++] = i;
            for (int j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int k = 0; k < prime_count; ++k) {
        int p = primes[k];
        int block_h = p % 4 + 1;
        int block_w = (p / 3) % 4 + 1;
        int radius = p % 2 + 1;

        for (int r0 = 0; r0 < rows; r0 += block_h) {
            int r1 = r0 + block_h;
            if (r1 > rows) {
                r1 = rows;
            }

            for (int c0 = 0; c0 < cols; c0 += block_w) {
                int c1 = c0 + block_w;
                if (c1 > cols) {
                    c1 = cols;
                }

                int block_sum = 0;
                for (int r = r0; r < r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c < c1; ++c) {
                        block_sum += src[base + c];
                    }
                }

                for (int r = r0; r < r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c < c1; ++c) {
                        int rr0 = r - radius;
                        int rr1 = r + radius;
                        int cc0 = c - radius;
                        int cc1 = c + radius;
                        if (rr0 < 0) rr0 = 0;
                        if (cc0 < 0) cc0 = 0;
                        if (rr1 >= rows) rr1 = rows - 1;
                        if (cc1 >= cols) cc1 = cols - 1;

                        int neigh_sum = 0;
                        int neigh_count = 0;
                        for (int rr = rr0; rr <= rr1; ++rr) {
                            int nbase = rr * cols;
                            for (int cc = cc0; cc <= cc1; ++cc) {
                                neigh_sum += src[nbase + cc];
                                ++neigh_count;
                            }
                        }

                        dst[base + c] += block_sum + neigh_sum / neigh_count;
                    }
                }
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_tiled_accumulator(const int *src, int rows, int cols, int n,
                                  unsigned char *is_prime, int *primes,
                                  int *dst) {
    if (!src || !is_prime || !primes || !dst || rows <= 0 || cols <= 0 || n < 0) {
        return 0;
    }

    int cells = rows * cols;
    for (int i = 0; i < cells;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + i), vzero, vl);
        i += (int)vl;
    }

    if (n < 2) {
        return 0;
    }

    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    int prime_count = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            primes[prime_count++] = i;
            for (int j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }

    for (int k = 0; k < prime_count; ++k) {
        int p = primes[k];
        int block_h = p % 4 + 1;
        int block_w = (p / 3) % 4 + 1;
        int radius = p % 2 + 1;

        for (int r0 = 0; r0 < rows; r0 += block_h) {
            int r1 = r0 + block_h;
            if (r1 > rows) {
                r1 = rows;
            }

            for (int c0 = 0; c0 < cols; c0 += block_w) {
                int c1 = c0 + block_w;
                if (c1 > cols) {
                    c1 = cols;
                }

                int block_sum = 0;
                for (int r = r0; r < r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c < c1; ++c) {
                        block_sum += src[base + c];
                    }
                }

                for (int r = r0; r < r1; ++r) {
                    int base = r * cols;
                    for (int c = c0; c < c1; ++c) {
                        int rr0 = r - radius;
                        int rr1 = r + radius;
                        int cc0 = c - radius;
                        int cc1 = c + radius;
                        if (rr0 < 0)
                            rr0 = 0;
                        if (cc0 < 0)
                            cc0 = 0;
                        if (rr1 >= rows)
                            rr1 = rows - 1;
                        if (cc1 >= cols)
                            cc1 = cols - 1;

                        int neigh_sum = 0;
                        int neigh_count = 0;
                        for (int rr = rr0; rr <= rr1; ++rr) {
                            int nbase = rr * cols;
                            for (int cc = cc0; cc <= cc1; ++cc) {
                                neigh_sum += src[nbase + cc];
                                ++neigh_count;
                            }
                        }

                        dst[base + c] += block_sum + neigh_sum / neigh_count;
                    }
                }
            }
        }
    }

    return prime_count;
}
