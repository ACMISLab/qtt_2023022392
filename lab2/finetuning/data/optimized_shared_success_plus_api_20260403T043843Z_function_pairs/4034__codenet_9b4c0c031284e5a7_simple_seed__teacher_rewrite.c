/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4034
 * Dataset record id: teacher::codenet_9b4c0c031284e5a7_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b4c0c031284e5a7_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int segment_sieve(long a, long b, unsigned char *is_prime_small, unsigned char *is_prime) {
    long n = b > a ? (b - a) : 0;
    for (long i = 0; i * i <= b; ++i) {
        is_prime_small[i] = 1;
    }
    for (long i = 0; i < n; ++i) {
        is_prime[i] = 1;
    }
    return (int)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int segment_sieve(long a, long b, unsigned char *is_prime_small, unsigned char *is_prime)
{
    long n = b > a ? (b - a) : 0;

    long small_count = 0;
    if (b >= 0) {
        long i = 0;
        while (i * i <= b) {
            ++i;
        }
        small_count = i;
    }

    for (long i = 0; i < small_count; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(small_count - i));
        vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(is_prime_small + i), v, vl);
        i += (long)vl;
    }

    for (long i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(is_prime + i), v, vl);
        i += (long)vl;
    }

    return (int)n;
}
