/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6420
 * Dataset record id: teacher::codenet_e8955ef5be08b051_simple_seed::skeleton_first_v1
 * sample_id: codenet_e8955ef5be08b051_simple_seed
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
int sieve_collect_primes(int N, unsigned char *is_prime, int *primes) {
    int count = 0;
    for (int i = 2; i <= N; ++i) {
        if (is_prime[i]) {
            primes[count++] = i;
            for (int j = i + i; j <= N; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_collect_primes(int N, unsigned char *is_prime, int *primes)
{
    int count = 0;
    for (int i = 2; i <= N; ++i) {
        if (is_prime[i]) {
            primes[count++] = i;

            int j = i + i;
            if (j > N) continue;

            const ptrdiff_t stride_bytes = (ptrdiff_t)i;
            while (j <= N) {
                const int remaining = N - j;
                const int nstores = remaining / i + 1;
                size_t vl = __riscv_vsetvl_e8m1((size_t)nstores);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)is_prime + j, stride_bytes, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
    return count;
}
