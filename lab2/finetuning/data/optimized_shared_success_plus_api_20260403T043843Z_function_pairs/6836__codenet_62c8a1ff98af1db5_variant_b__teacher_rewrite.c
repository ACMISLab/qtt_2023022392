/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6836
 * Dataset record id: teacher::codenet_62c8a1ff98af1db5_variant_b::grounded_direct_v1
 * sample_id: codenet_62c8a1ff98af1db5_variant_b
 * split: val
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
void accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *out) {
    int cache_key[257];
    unsigned char cache_valid[257];
    unsigned char cache_prime[257];

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < 257; ++i) {
        cache_key[i] = 0;
        cache_valid[i] = 0;
        cache_prime[i] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + r * cols;
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                const int *src_row = matrix + nr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int x = src_row[nc];
                    int is_prime = 0;

                    if (x >= 2) {
                        unsigned int h = (unsigned int)x % 257u;
                        if (cache_valid[h] && cache_key[h] == x) {
                            is_prime = cache_prime[h];
                        } else {
                            if (x == 2) {
                                is_prime = 1;
                            } else if ((x & 1) == 0) {
                                is_prime = 0;
                            } else {
                                is_prime = 1;
                                for (int d = 3; d <= x / d; d += 2) {
                                    if (x % d == 0) {
                                        is_prime = 0;
                                        break;
                                    }
                                }
                            }
                            cache_valid[h] = 1;
                            cache_key[h] = x;
                            cache_prime[h] = (unsigned char)is_prime;
                        }
                    }

                    sum += is_prime;
                }
            }

            out_row[c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *out) {
    int cache_key[257];
    unsigned char cache_valid[257];
    unsigned char cache_prime[257];
    extern void *malloc(size_t);
    extern void *calloc(size_t, size_t);
    extern void free(void *);

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < 257; ++i) {
        cache_key[i] = 0;
        cache_valid[i] = 0;
        cache_prime[i] = 0;
    }

    int *prime_rows = (int *)malloc((size_t)3u * (size_t)cols * sizeof(int));
    int *zero_row = (int *)calloc((size_t)cols, sizeof(int));
    if (!prime_rows || !zero_row) {
        free(prime_rows);
        free(zero_row);
        for (int r = 0; r < rows; ++r) {
            int *out_row = out + r * cols;
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if ((unsigned)nr >= (unsigned)rows) {
                        continue;
                    }
                    const int *src_row = matrix + (size_t)nr * (size_t)cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if ((unsigned)nc >= (unsigned)cols) {
                            continue;
                        }

                        int x = src_row[nc];
                        int is_prime = 0;
                        if (x >= 2) {
                            unsigned int h = (unsigned int)x % 257u;
                            if (cache_valid[h] && cache_key[h] == x) {
                                is_prime = cache_prime[h];
                            } else {
                                if (x == 2) {
                                    is_prime = 1;
                                } else if ((x & 1) == 0) {
                                    is_prime = 0;
                                } else {
                                    is_prime = 1;
                                    for (int d = 3; d <= x / d; d += 2) {
                                        if (x % d == 0) {
                                            is_prime = 0;
                                            break;
                                        }
                                    }
                                }
                                cache_valid[h] = 1;
                                cache_key[h] = x;
                                cache_prime[h] = (unsigned char)is_prime;
                            }
                        }
                        sum += is_prime;
                    }
                }
                out_row[c] = sum;
            }
        }
        return;
    }

#define COMPUTE_PRIME_ROW(RIDX, DSTPTR)                                                          \
    do {                                                                                         \
        const int *src_row__ = matrix + (size_t)(RIDX) * (size_t)cols;                            \
        for (int c__ = 0; c__ < cols; ++c__) {                                                    \
            int x__ = src_row__[c__];                                                             \
            int is_prime__ = 0;                                                                   \
            if (x__ >= 2) {                                                                       \
                unsigned int h__ = (unsigned int)x__ % 257u;                                      \
                if (cache_valid[h__] && cache_key[h__] == x__) {                                  \
                    is_prime__ = cache_prime[h__];                                                \
                } else {                                                                          \
                    if (x__ == 2) {                                                               \
                        is_prime__ = 1;                                                           \
                    } else if ((x__ & 1) == 0) {                                                  \
                        is_prime__ = 0;                                                           \
                    } else {                                                                      \
                        is_prime__ = 1;                                                           \
                        for (int d__ = 3; d__ <= x__ / d__; d__ += 2) {                            \
                            if (x__ % d__ == 0) {                                                 \
                                is_prime__ = 0;                                                   \
                                break;                                                            \
                            }                                                                      \
                        }                                                                          \
                    }                                                                              \
                    cache_valid[h__] = 1;                                                         \
                    cache_key[h__] = x__;                                                         \
                    cache_prime[h__] = (unsigned char)is_prime__;                                 \
                }                                                                                  \
            }                                                                                      \
            (DSTPTR)[c__] = is_prime__;                                                           \
        }                                                                                          \
    } while (0)

    int *buf0 = prime_rows;
    int *buf1 = prime_rows + cols;
    int *buf2 = prime_rows + 2 * cols;

    COMPUTE_PRIME_ROW(0, buf0);
    if (rows > 1) {
        COMPUTE_PRIME_ROW(1, buf1);
    }

    for (int r = 0; r < rows; ++r) {
        if (r + 2 < rows) {
            int *dst = ((r + 2) % 3 == 0) ? buf0 : ((r + 2) % 3 == 1) ? buf1 : buf2;
            COMPUTE_PRIME_ROW(r + 2, dst);
        }

        const int *prev =
            (r == 0) ? zero_row : (((r - 1) % 3 == 0) ? buf0 : ((r - 1) % 3 == 1) ? buf1 : buf2);
        const int *cur = ((r % 3 == 0) ? buf0 : (r % 3 == 1) ? buf1 : buf2);
        const int *next =
            (r + 1 >= rows) ? zero_row : (((r + 1) % 3 == 0) ? buf0 : ((r + 1) % 3 == 1) ? buf1 : buf2);

        int *out_row = out + (size_t)r * (size_t)cols;

        if (cols == 1) {
            out_row[0] = prev[0] + cur[0] + next[0];
            continue;
        }

        {
            int sum = 0;
            sum += prev[0] + cur[0] + next[0];
            sum += prev[1] + cur[1] + next[1];
            out_row[0] = sum;
        }

        int c = 1;
        const int limit = cols - 1;
        while (c < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));

            vint32m1_t s = __riscv_vmv_v_x_i32m1(0, vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(prev + (c - 1)), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(prev + c), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(prev + (c + 1)), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(cur + (c - 1)), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(cur + c), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(cur + (c + 1)), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(next + (c - 1)), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(next + c), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1((const int32_t *)(next + (c + 1)), vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), s, vl);
            c += (int)vl;
        }

        {
            const int last = cols - 1;
            int sum = 0;
            sum += prev[last - 1] + cur[last - 1] + next[last - 1];
            sum += prev[last] + cur[last] + next[last];
            out_row[last] = sum;
        }
    }

    free(prime_rows);
    free(zero_row);
}
