/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2374
 * Dataset record id: teacher::codenet_562f4618eacd05cd_variant_b::grounded_direct_v1
 * sample_id: codenet_562f4618eacd05cd_variant_b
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
int sieve_prime_neighborhood_map(int n, int rows, int cols, int map[rows][cols]) {
    if (rows <= 0 || cols <= 0 || n <= 2) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            map[r][c] = 0;
        }
    }

    unsigned char is_prime[n];
    for (int i = 0; i < n; ++i) {
        is_prime[i] = 1;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p < n; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        for (int j = p * p; j < n; j += p) {
            is_prime[j] = 0;
        }
    }

    int prime_count = 0;
    for (int x = 2; x < n; ++x) {
        if (!is_prime[x]) {
            continue;
        }
        ++prime_count;

        int center_r = (x / cols) % rows;
        int center_c = x % cols;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = center_r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = center_c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                map[rr][cc] += 1;
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_prime_neighborhood_map(int n, int rows, int cols, int map[rows][cols])
{
    if (rows <= 0 || cols <= 0 || n <= 2) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int32_t *row_ptr = (int32_t *)&map[r][0];
        int remaining = cols;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(row_ptr, vz, vl);
            row_ptr += vl;
            remaining -= (int)vl;
        }
    }

    unsigned char is_prime[n];
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(&is_prime[i], ones, vl);
        i += (int)vl;
    }
    is_prime[0] = 0;
    is_prime[1] = 0;

    for (int p = 2; p * p < n; ++p) {
        if (!is_prime[p]) {
            continue;
        }
        int j = p * p;
        unsigned char *ptr = &is_prime[j];
        const ptrdiff_t stride_b = (ptrdiff_t)p;
        while (j < n) {
            int count = (n - j + p - 1) / p;
            size_t vl = __riscv_vsetvl_e8m1((size_t)count);
            vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1(ptr, stride_b, v0, vl);
            j += (int)vl * p;
            ptr += (ptrdiff_t)vl * p;
        }
    }

    int prime_count = 0;
    for (int x = 2; x < n; ++x) {
        if (!is_prime[x]) {
            continue;
        }
        ++prime_count;

        int center_r = (x / cols) % rows;
        int center_c = x % cols;

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = center_r + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = center_c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                map[rr][cc] += 1;
            }
        }
    }

    return prime_count;
}
