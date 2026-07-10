/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5842
 * Dataset record id: teacher::codenet_f51bfc25c90817d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_f51bfc25c90817d9_simple_seed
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
void sieve_mark_non_primes_2n(int n, _Bool *restrict prime) {
    int limit = n * 2;
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i <= limit; ++i) {
        if (prime[i]) {
            for (int j = i * 2; j <= limit; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_non_primes_2n(int n, _Bool *restrict prime)
{
    int limit = n * 2;
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= limit; ++i) {
        if (prime[i]) {
            uint8_t *prime_u8 = (uint8_t *)prime;
            const ptrdiff_t stride = (ptrdiff_t)i;

            int j = i * 2;
            while (j <= limit) {
                size_t avl = (size_t)((limit - j) / i + 1);
                size_t vl = __riscv_vsetvl_e8m1(avl);

                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(prime_u8 + j, stride, vz, vl);

                j += (int)(vl * (size_t)i);
            }
        }
    }
}
