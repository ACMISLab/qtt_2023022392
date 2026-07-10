/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4175
 * Dataset record id: teacher::codenet_a0350dceec13692d_simple_seed::grounded_direct_v1
 * sample_id: codenet_a0350dceec13692d_simple_seed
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
int sieve_primes(int n, unsigned char *restrict isPrime, int *restrict prime) {
    int prime_count = 0;
    for (int i = 0; i < n; ++i) {
        isPrime[i] = 1;
    }
    if (n > 0) isPrime[0] = 0;
    if (n > 1) isPrime[1] = 0;

    for (int i = 2; i < n; ++i) {
        if (isPrime[i]) {
            prime[prime_count++] = i;
            for (int j = 2 * i; j < n; j += i) {
                isPrime[j] = 0;
            }
        }
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_primes(int n, unsigned char *restrict isPrime, int *restrict prime)
{
    int prime_count = 0;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(isPrime + i), vone, vl);
        i += (int)vl;
    }

    if (n > 0) isPrime[0] = (unsigned char)0;
    if (n > 1) isPrime[1] = (unsigned char)0;

    for (int p = 2; p < n; ++p) {
        if (isPrime[p]) {
            prime[prime_count++] = p;
            int j = p + p;
            if (j < n) {
                int count = (n - j + p - 1) / p;
                while (count > 0) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)count);
                    vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                    __riscv_vsse8_v_u8m1((uint8_t *)(isPrime + j), p, vzero, vl);
                    j += (int)vl * p;
                    count -= (int)vl;
                }
            }
        }
    }

    return prime_count;
}
