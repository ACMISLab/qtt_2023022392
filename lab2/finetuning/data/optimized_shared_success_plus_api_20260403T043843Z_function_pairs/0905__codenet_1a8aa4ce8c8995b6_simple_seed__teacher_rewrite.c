/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0905
 * Dataset record id: teacher::codenet_1a8aa4ce8c8995b6_simple_seed::grounded_direct_v1
 * sample_id: codenet_1a8aa4ce8c8995b6_simple_seed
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
void simple_sieve(int *restrict is_prime, int prime_max) {
    for (int i = 0; i < prime_max; ++i) {
        is_prime[i] = 1;
    }
    if (prime_max > 0) {
        is_prime[0] = 0;
    }
    if (prime_max > 1) {
        is_prime[1] = 0;
    }
    for (int i = 2; i * i < prime_max; ++i) {
        if (is_prime[i]) {
            for (int j = (i << 1); j < prime_max; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_sieve(int *restrict is_prime, int prime_max)
{
    for (int i = 0; i < prime_max; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(prime_max - i));
        vint32m8_t vone = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(is_prime + i), vone, vl);
        i += (int)vl;
    }

    if (prime_max > 0) {
        is_prime[0] = 0;
    }
    if (prime_max > 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i * i < prime_max; ++i) {
        if (is_prime[i]) {
            for (int j = (i << 1); j < prime_max; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
