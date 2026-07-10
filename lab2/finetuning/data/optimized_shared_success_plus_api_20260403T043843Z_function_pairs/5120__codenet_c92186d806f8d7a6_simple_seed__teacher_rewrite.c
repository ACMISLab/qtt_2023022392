/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5120
 * Dataset record id: teacher::codenet_c92186d806f8d7a6_simple_seed::grounded_direct_v1
 * sample_id: codenet_c92186d806f8d7a6_simple_seed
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
int sieve_primes_simple(int n, int *restrict prime, unsigned char *restrict is_prime) {
    int p = 0;
    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[p++] = i;
            for (int j = 2 * i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_primes_simple(int n, int *restrict prime, unsigned char *restrict is_prime)
{
    int p = 0;

    if (n < 0) {
        return 0;
    }

    unsigned char *dst = is_prime;
    size_t count = (size_t)n + 1u;
    while (count) {
        size_t vl = __riscv_vsetvl_e8m1(count);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1(dst, vone, vl);
        dst += vl;
        count -= vl;
    }

    is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[p++] = i;
            int j = i + i;
            if (j <= n) {
                unsigned char *ptr = is_prime + j;
                int remaining = (n - j) / i + 1;
                ptrdiff_t byte_stride = (ptrdiff_t)i;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                    vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1(ptr, byte_stride, vz, vl);
                    ptr += (ptrdiff_t)vl * (ptrdiff_t)i;
                    remaining -= (int)vl;
                }
            }
        }
    }

    return p;
}
