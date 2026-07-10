/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3626
 * Dataset record id: teacher::codenet_8b1643bae019db99_variant_b::grounded_direct_v1
 * sample_id: codenet_8b1643bae019db99_variant_b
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
int build_prime_heatmap(int max_n, int rows, int cols,
                        int *is_composite, int *primes,
                        int *heatmap, int *neighbor_sum)
{
    if (max_n < 2 || rows <= 0 || cols <= 0 ||
        is_composite == 0 || primes == 0 || heatmap == 0 || neighbor_sum == 0) {
        return 0;
    }

    int cells = rows * cols;
    for (int i = 0; i <= max_n; ++i) {
        is_composite[i] = 0;
    }
    for (int i = 0; i < cells; ++i) {
        heatmap[i] = 0;
        neighbor_sum[i] = 0;
    }

    int count = 0;
    primes[count++] = 2;
    heatmap[2 % cells] += 1;

    for (int i = 3; i <= max_n; i += 2) {
        if (is_composite[i] == 0) {
            primes[count++] = i;
            heatmap[(i / 2) % cells] += 1;

            if (i <= max_n / i) {
                for (int j = i * i; j <= max_n; j += (i << 1)) {
                    is_composite[j] = 1;
                }
            }
        }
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
                    sum += heatmap[rr * cols + cc];
                }
            }
            neighbor_sum[r * cols + c] = sum;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_prime_heatmap(int max_n, int rows, int cols, int *is_composite, int *primes, int *heatmap, int *neighbor_sum)
{
    if (max_n < 2 || rows <= 0 || cols <= 0 ||
        is_composite == 0 || primes == 0 || heatmap == 0 || neighbor_sum == 0) {
        return 0;
    }

    int cells = rows * cols;

    int i = 0;
    int composite_len = max_n + 1;
    while (i < composite_len) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(composite_len - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(is_composite + i), vz, vl);
        i += (int)vl;
    }

    i = 0;
    while (i < cells) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(cells - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(heatmap + i), vz, vl);
        __riscv_vse32_v_i32m8((int32_t *)(neighbor_sum + i), vz, vl);
        i += (int)vl;
    }

    int count = 0;
    primes[count++] = 2;
    heatmap[2 % cells] += 1;

    for (i = 3; i <= max_n; i += 2) {
        if (is_composite[i] == 0) {
            primes[count++] = i;
            heatmap[(i / 2) % cells] += 1;

            if (i <= max_n / i) {
                for (int j = i * i; j <= max_n; j += (i << 1)) {
                    is_composite[j] = 1;
                }
            }
        }
    }

    if (neighbor_sum == heatmap) {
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
                        sum += heatmap[rr * cols + cc];
                    }
                }
                neighbor_sum[r * cols + c] = sum;
            }
        }
        return count;
    }

    for (int r = 0; r < rows; ++r) {
        int out_base = r * cols;

        if (cols == 1) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                sum += heatmap[rr * cols];
            }
            neighbor_sum[out_base] = sum;
            continue;
        }

        {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = 0; cc <= 1; ++cc) {
                    sum += heatmap[rr * cols + cc];
                }
            }
            neighbor_sum[out_base] = sum;
        }

        if (cols > 2) {
            const int *row_up = (r > 0) ? (heatmap + (r - 1) * cols) : (const int *)0;
            const int *row_mid = heatmap + r * cols;
            const int *row_dn = (r + 1 < rows) ? (heatmap + (r + 1) * cols) : (const int *)0;

            int c = 1;
            int interior = cols - 2;
            while (interior > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)interior);
                vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

                if (row_up) {
                    vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, a0, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, a1, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, a2, vl);
                }

                {
                    vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c), vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, b0, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, b1, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, b2, vl);
                }

                if (row_dn) {
                    vint32m1_t d0 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c - 1), vl);
                    vint32m1_t d1 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
                    vint32m1_t d2 = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c + 1), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, d0, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, d1, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, d2, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(neighbor_sum + out_base + c), vacc, vl);

                c += (int)vl;
                interior -= (int)vl;
            }
        }

        {
            int c = cols - 1;
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int cc = cols - 2; cc <= cols - 1; ++cc) {
                    sum += heatmap[rr * cols + cc];
                }
            }
            neighbor_sum[out_base + c] = sum;
        }
    }

    return count;
}
