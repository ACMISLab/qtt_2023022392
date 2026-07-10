/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2032
 * Dataset record id: teacher::codenet_495837eed3e29f87_variant_b::grounded_direct_v1
 * sample_id: codenet_495837eed3e29f87_variant_b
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
int accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *neighbor_counts, unsigned char *prime_cache, int cache_size) {
    if (!matrix || !neighbor_counts || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            neighbor_counts[base + c] = 0;
        }
    }

    int prime_total = 0;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int value = matrix[row_base + c];
            int is_prime = 0;

            if (value >= 2) {
                if (prime_cache && value < cache_size && prime_cache[value] == 1) {
                    is_prime = 1;
                } else if (prime_cache && value < cache_size && prime_cache[value] == 2) {
                    is_prime = 0;
                } else {
                    is_prime = 1;
                    for (int d = 2; (long long)d * (long long)d <= (long long)value; ++d) {
                        if (value % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                    if (prime_cache && value < cache_size) {
                        prime_cache[value] = (unsigned char)(is_prime ? 1 : 2);
                    }
                }
            }

            if (is_prime) {
                ++prime_total;

                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                for (int rr = r0; rr <= r1; ++rr) {
                    int out_base = rr * cols;
                    for (int cc = c0; cc <= c1; ++cc) {
                        neighbor_counts[out_base + cc] += 1;
                    }
                }
            }
        }
    }

    return prime_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *neighbor_counts, unsigned char *prime_cache, int cache_size)
{
    if (!matrix || !neighbor_counts || rows <= 0 || cols <= 0) {
        return 0;
    }

    void *malloc(size_t);
    void free(void *);

    int *prime_prev = (int *)malloc((size_t)cols * sizeof(int));
    int *prime_curr = (int *)malloc((size_t)cols * sizeof(int));
    int *prime_next = (int *)malloc((size_t)cols * sizeof(int));
    int *hprev = (int *)malloc((size_t)cols * sizeof(int));
    int *hcurr = (int *)malloc((size_t)cols * sizeof(int));
    int *hnext = (int *)malloc((size_t)cols * sizeof(int));

    if (!prime_prev || !prime_curr || !prime_next || !hprev || !hcurr || !hnext) {
        if (prime_prev) {
            free(prime_prev);
        }
        if (prime_curr) {
            free(prime_curr);
        }
        if (prime_next) {
            free(prime_next);
        }
        if (hprev) {
            free(hprev);
        }
        if (hcurr) {
            free(hcurr);
        }
        if (hnext) {
            free(hnext);
        }

        int total = rows * cols;
        for (int i = 0; i < total; ++i) {
            neighbor_counts[i] = 0;
        }

        int prime_total = 0;
        for (int r = 0; r < rows; ++r) {
            int row_base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int value = matrix[row_base + c];
                int is_prime = 0;

                if (value >= 2) {
                    if (prime_cache && value < cache_size && prime_cache[value] == 1) {
                        is_prime = 1;
                    } else if (prime_cache && value < cache_size && prime_cache[value] == 2) {
                        is_prime = 0;
                    } else {
                        is_prime = 1;
                        for (int d = 2; (long long)d * (long long)d <= (long long)value; ++d) {
                            if (value % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                        if (prime_cache && value < cache_size) {
                            prime_cache[value] = (unsigned char)(is_prime ? 1 : 2);
                        }
                    }
                }

                if (is_prime) {
                    ++prime_total;

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    for (int rr = r0; rr <= r1; ++rr) {
                        int out_base = rr * cols;
                        for (int cc = c0; cc <= c1; ++cc) {
                            neighbor_counts[out_base + cc] += 1;
                        }
                    }
                }
            }
        }

        return prime_total;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(rows * cols));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime_prev + c), vzero, vl);
        __riscv_vse32_v_i32m1((int32_t *)(hprev + c), vzero, vl);
        c += (int)vl;
    }

    for (int c = 0; c < cols; ++c) {
        int value = matrix[c];
        int is_prime = 0;

        if (value >= 2) {
            if (prime_cache && value < cache_size && prime_cache[value] == 1) {
                is_prime = 1;
            } else if (prime_cache && value < cache_size && prime_cache[value] == 2) {
                is_prime = 0;
            } else {
                is_prime = 1;
                for (int d = 2; (long long)d * (long long)d <= (long long)value; ++d) {
                    if (value % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
                if (prime_cache && value < cache_size) {
                    prime_cache[value] = (unsigned char)(is_prime ? 1 : 2);
                }
            }
        }

        prime_curr[c] = is_prime;
    }

    if (rows > 1) {
        const int *row1 = matrix + cols;
        for (int c = 0; c < cols; ++c) {
            int value = row1[c];
            int is_prime = 0;

            if (value >= 2) {
                if (prime_cache && value < cache_size && prime_cache[value] == 1) {
                    is_prime = 1;
                } else if (prime_cache && value < cache_size && prime_cache[value] == 2) {
                    is_prime = 0;
                } else {
                    is_prime = 1;
                    for (int d = 2; (long long)d * (long long)d <= (long long)value; ++d) {
                        if (value % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                    if (prime_cache && value < cache_size) {
                        prime_cache[value] = (unsigned char)(is_prime ? 1 : 2);
                    }
                }
            }

            prime_next[c] = is_prime;
        }
    } else {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prime_next + c), vzero, vl);
            c += (int)vl;
        }
    }

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prime_curr + c), vl);
        int left = (c == 0) ? 0 : prime_curr[c - 1];
        int right = (c + (int)vl >= cols) ? 0 : prime_curr[c + (int)vl];
        vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(v, left, vl);
        vint32m1_t vright = __riscv_vslide1down_vx_i32m1(v, right, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(v, vleft, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
        __riscv_vse32_v_i32m1((int32_t *)(hcurr + c), vsum, vl);
        c += (int)vl;
    }

    if (rows > 1) {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prime_next + c), vl);
            int left = (c == 0) ? 0 : prime_next[c - 1];
            int right = (c + (int)vl >= cols) ? 0 : prime_next[c + (int)vl];
            vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(v, left, vl);
            vint32m1_t vright = __riscv_vslide1down_vx_i32m1(v, right, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
            __riscv_vse32_v_i32m1((int32_t *)(hnext + c), vsum, vl);
            c += (int)vl;
        }
    } else {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(hnext + c), vzero, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prime_curr + c), vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            c += (int)vl;
        }

        int out_base = r * cols;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(hprev + c), vl);
            vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(hcurr + c), vl);
            vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(hnext + c), vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(v0, v1, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v2, vl);
            __riscv_vse32_v_i32m1((int32_t *)(neighbor_counts + out_base + c), vsum, vl);
            c += (int)vl;
        }

        if (r + 1 >= rows) {
            break;
        }

        {
            int *tmp = prime_prev;
            prime_prev = prime_curr;
            prime_curr = prime_next;
            prime_next = tmp;

            tmp = hprev;
            hprev = hcurr;
            hcurr = hnext;
            hnext = tmp;
        }

        if (r + 2 < rows) {
            const int *rowp = matrix + (r + 2) * cols;
            for (int c = 0; c < cols; ++c) {
                int value = rowp[c];
                int is_prime = 0;

                if (value >= 2) {
                    if (prime_cache && value < cache_size && prime_cache[value] == 1) {
                        is_prime = 1;
                    } else if (prime_cache && value < cache_size && prime_cache[value] == 2) {
                        is_prime = 0;
                    } else {
                        is_prime = 1;
                        for (int d = 2; (long long)d * (long long)d <= (long long)value; ++d) {
                            if (value % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                        if (prime_cache && value < cache_size) {
                            prime_cache[value] = (unsigned char)(is_prime ? 1 : 2);
                        }
                    }
                }

                prime_next[c] = is_prime;
            }

            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prime_next + c), vl);
                int left = (c == 0) ? 0 : prime_next[c - 1];
                int right = (c + (int)vl >= cols) ? 0 : prime_next[c + (int)vl];
                vint32m1_t vleft = __riscv_vslide1up_vx_i32m1(v, left, vl);
                vint32m1_t vright = __riscv_vslide1down_vx_i32m1(v, right, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                __riscv_vse32_v_i32m1((int32_t *)(hnext + c), vsum, vl);
                c += (int)vl;
            }
        } else {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(prime_next + c), vzero, vl);
                __riscv_vse32_v_i32m1((int32_t *)(hnext + c), vzero, vl);
                c += (int)vl;
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vsum, 1);
    int prime_total = tmp[0];

    free(prime_prev);
    free(prime_curr);
    free(prime_next);
    free(hprev);
    free(hcurr);
    free(hnext);

    return prime_total;
}
