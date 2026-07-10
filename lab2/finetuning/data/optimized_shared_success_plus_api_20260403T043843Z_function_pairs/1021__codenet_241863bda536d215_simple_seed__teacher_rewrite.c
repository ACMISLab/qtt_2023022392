/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1021
 * Dataset record id: teacher::codenet_241863bda536d215_simple_seed::grounded_direct_v1
 * sample_id: codenet_241863bda536d215_simple_seed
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
int eratosthenes_simple(int n, unsigned char *sieve, int *primes) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        sieve[i] = 0;
    }
    if (n > 0) sieve[0] = 1;
    if (n > 1) sieve[1] = 1;
    for (int i = 2; i < n; ++i) {
        if (sieve[i]) continue;
        primes[count++] = i;
        for (int j = i + i; j < n; j += i) {
            sieve[j] = 1;
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eratosthenes_simple(int n, unsigned char *sieve, int *primes)
{
    int count = 0;

    if (n > 0) {
        size_t nn = (size_t)n;
        for (size_t i = 0; i < nn; ) {
            size_t vl = __riscv_vsetvl_e8m8(nn - i);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vse8_v_u8m8((uint8_t *)(sieve + i), vz, vl);
            i += vl;
        }
    }

    if (n > 0) sieve[0] = 1;
    if (n > 1) sieve[1] = 1;

    for (int i = 2; i < n; ++i) {
        if (sieve[i]) continue;

        primes[count++] = i;

        size_t nn = (size_t)n;
        size_t step = (size_t)i;
        for (size_t j = step + step; j < nn; ) {
            size_t remaining = nn - j;
            size_t m = (remaining + step - 1) / step;
            size_t vl = __riscv_vsetvl_e8m8(m);
            vuint8m8_t vone = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
            __riscv_vsse8_v_u8m8((uint8_t *)(sieve + j), (ptrdiff_t)step, vone, vl);
            j += vl * step;
        }
    }

    return count;
}
