/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1829
 * Dataset record id: teacher::codenet_41d929aaf7c0e100_simple_seed::grounded_direct_v1
 * sample_id: codenet_41d929aaf7c0e100_simple_seed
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
int sieve_count_primes(int n, unsigned char *restrict is_prime) {
    int p = 0;
    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1u;
    }
    if (n >= 0) is_prime[0] = 0u;
    if (n >= 1) is_prime[1] = 0u;

    for (int i = 2; i <= n; ++i) {
        unsigned char prime = is_prime[i];
        p += prime ? 1 : 0;
        for (int j = i + i; j <= n; j += i) {
            is_prime[j] = prime ? 0u : is_prime[j];
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_count_primes(int n, unsigned char *restrict is_prime)
{
    if (n < 0) return 0;

    int n1 = n + 1;

    int word_count = n1 >> 2;
    int iword = 0;
    int32_t *p32 = (int32_t *)(void *)is_prime;

    while (iword < word_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(word_count - iword));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1((int32_t)0x01010101, vl);
        __riscv_vse32_v_i32m1(p32 + iword, vone, vl);
        iword += (int)vl;
    }

    for (int k = (word_count << 2); k < n1; ++k) {
        is_prime[k] = 1u;
    }

    is_prime[0] = 0u;
    if (n >= 1) is_prime[1] = 0u;

    for (int i = 2; (long long)i * (long long)i <= (long long)n; ++i) {
        if (is_prime[i]) {
            int j = i * i;
            for (; j <= n; j += i) {
                is_prime[j] = 0u;
            }
        }
    }

    int p = 0;
    for (int i = 2; i <= n; ++i) {
        p += is_prime[i] ? 1 : 0;
    }
    return p;
}
