/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6933
 * Dataset record id: teacher::codenet_85bb41d2c9882405_variant_b::grounded_direct_v1
 * sample_id: codenet_85bb41d2c9882405_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int prime_multiples_neighborhood(int n, unsigned char *prime, int *mask, int *heat)
{
    int width;
    int i;
    int j;
    int r;
    int c;
    int prime_count = 0;
    int total = 0;

    if (n < 1) {
        return 0;
    }

    width = n + 1;

    for (r = 0; r < width; ++r) {
        for (c = 0; c < width; ++c) {
            mask[r * width + c] = 0;
            heat[r * width + c] = 0;
        }
    }

    for (i = 0; i <= n; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;

    for (i = 2; i <= n; ++i) {
        if (prime[i]) {
            for (j = i + i; j <= n; j += i) {
                prime[j] = 0;
            }
            prime_count++;
        }
    }

    for (i = 2; i <= n; ++i) {
        if (!prime[i]) {
            continue;
        }
        for (j = i; j <= n; j += i) {
            mask[i * width + j] = 1;
        }
    }

    for (r = 1; r < n; ++r) {
        for (c = 1; c < n; ++c) {
            int sum = 0;
            int dr;
            int dc;
            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    sum += mask[(r + dr) * width + (c + dc)];
                }
            }
            heat[r * width + c] = sum;
        }
    }

    for (i = 2; i <= n; ++i) {
        if (prime[i]) {
            total += heat[i * width + i];
        }
    }

    return total + prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>

int prime_multiples_neighborhood(int n, unsigned char *prime, int *mask, int *heat)
{
    int prime_count = 0;
    int total = 0;

    if (n < 1) {
        return 0;
    }

    int width = n + 1;

    {
        size_t total_elems = (size_t)width * (size_t)width;
        size_t idx = 0;
        while (idx < total_elems) {
            size_t vl = __riscv_vsetvl_e32m1(total_elems - idx);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(mask + idx, z, vl);
            __riscv_vse32_v_i32m1(heat + idx, z, vl);
            idx += vl;
        }
    }

    {
        size_t len = (size_t)width;
        size_t i = 0;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e8m1(len - i);
            vuint8m1_t one = __riscv_vmv_v_x_u8m1((unsigned char)1, vl);
            __riscv_vse8_v_u8m1(prime + i, one, vl);
            i += vl;
        }
    }
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (prime[i]) {
            for (int j = i + i; j <= n; j += i) {
                prime[j] = 0;
            }
            prime_count++;
        }
    }

    for (int i = 2; i <= n; ++i) {
        if (!prime[i]) {
            continue;
        }
        for (int j = i; j <= n; j += i) {
            mask[i * width + j] = 1;
        }
    }

    for (int r = 1; r < n; ++r) {
        int *heat_row = heat + (size_t)r * (size_t)width;
        const int *row_m1 = mask + (size_t)(r - 1) * (size_t)width;
        const int *row_0 = mask + (size_t)r * (size_t)width;
        const int *row_p1 = mask + (size_t)(r + 1) * (size_t)width;

        int c = 1;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - c));

            vint32m1_t s = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_m1 + c, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl), vl);

            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_0 + (c - 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_0 + c, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_0 + (c + 1), vl), vl);

            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_p1 + c, vl), vl);
            s = __riscv_vadd_vv_i32m1(s, __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl), vl);

            __riscv_vse32_v_i32m1(heat_row + c, s, vl);
            c += (int)vl;
        }
    }

    for (int i = 2; i <= n; ++i) {
        if (prime[i]) {
            total += heat[i * width + i];
        }
    }

    return total + prime_count;
}
