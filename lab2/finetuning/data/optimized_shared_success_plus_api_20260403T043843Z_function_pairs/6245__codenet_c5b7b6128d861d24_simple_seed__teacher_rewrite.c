/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6245
 * Dataset record id: teacher::codenet_c5b7b6128d861d24_simple_seed::whitelist_strict_v1
 * sample_id: codenet_c5b7b6128d861d24_simple_seed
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
int sieve_collect_primes(int n, unsigned char *restrict isPrime, int *restrict primes) {
    int prime_count = 0;
    for (int i = 2; i <= n; ++i) {
        if (!isPrime[i]) {
            primes[prime_count++] = i;
            for (int j = i; j <= n; j += i) {
                isPrime[j] = 1;
            }
        }
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_collect_primes(int n, unsigned char *restrict isPrime, int *restrict primes)
{
    int prime_count = 0;
    if (n < 2) {
        return 0;
    }

    for (int i = 2; i <= n; ++i) {
        if (!isPrime[i]) {
            primes[prime_count++] = i;

            int remaining = n / i;
            unsigned char *base = isPrime + i;
            ptrdiff_t bstride = (ptrdiff_t)i;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(void *)base, bstride, vone, vl);
                base += (ptrdiff_t)vl * bstride;
                remaining -= (int)vl;
            }
        }
    }

    return prime_count;
}
