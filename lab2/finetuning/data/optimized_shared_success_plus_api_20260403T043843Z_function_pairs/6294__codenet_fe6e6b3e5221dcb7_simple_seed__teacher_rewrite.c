/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6294
 * Dataset record id: teacher::codenet_fe6e6b3e5221dcb7_simple_seed::whitelist_strict_v1
 * sample_id: codenet_fe6e6b3e5221dcb7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed_segmented_sieve(long a, long b, unsigned char *restrict is_prime_small, unsigned char *restrict is_prime) {
    for (long i = 2; i * i <= b; ++i) {
        if (is_prime_small[i]) {
            for (long j = 2 * i; j * j <= b; j += i) {
                is_prime_small[j] = 0;
            }
            for (long j = ((a + i) / i) * i; j <= b; j += i) {
                is_prime[j - a - 1] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_segmented_sieve(long a, long b, unsigned char *restrict is_prime_small, unsigned char *restrict is_prime)
{
    long limit = 0;
    if (b >= 0) {
        unsigned long long ub = (unsigned long long)b;
        unsigned long long lo = 0;
        unsigned long long hi = 3037000500ULL;
        while (lo <= hi) {
            unsigned long long mid = (lo + hi) >> 1;
            unsigned long long sq = mid * mid;
            if (sq <= ub) {
                limit = (long)mid;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }

    for (long i = 2; i <= limit; ++i) {
        if (!is_prime_small[i]) {
            continue;
        }

        long j_small = 2 * i;
        if (j_small <= limit) {
            ptrdiff_t byte_stride = (ptrdiff_t)i;
            unsigned char *p = is_prime_small + j_small;
            size_t remaining = (size_t)((limit - j_small) / i) + 1u;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)p, byte_stride, vzero, vl);
                p += (ptrdiff_t)vl * byte_stride;
                remaining -= vl;
            }
        }

        long j = ((a + i) / i) * i;
        if (j <= b) {
            ptrdiff_t byte_stride = (ptrdiff_t)i;
            unsigned char *p = is_prime + (j - a - 1);
            size_t remaining = (size_t)((b - j) / i) + 1u;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)p, byte_stride, vzero, vl);
                p += (ptrdiff_t)vl * byte_stride;
                remaining -= vl;
            }
        }
    }
}
