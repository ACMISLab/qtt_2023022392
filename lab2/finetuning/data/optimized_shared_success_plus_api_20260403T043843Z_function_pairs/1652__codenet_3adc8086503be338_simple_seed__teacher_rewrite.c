/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1652
 * Dataset record id: teacher::codenet_3adc8086503be338_simple_seed::grounded_direct_v1
 * sample_id: codenet_3adc8086503be338_simple_seed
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
int collect_primes(int max_n, unsigned char *sieve, int *primes) {
    int prime_count = 0;
    for (int i = 2; i < max_n; ++i) {
        if (sieve[i]) {
            continue;
        }
        primes[prime_count++] = i;
        for (int j = i + i; j < max_n; j += i) {
            sieve[j] = 1;
        }
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes(int max_n, unsigned char *sieve, int *primes)
{
    int prime_count = 0;
    if (max_n <= 2) {
        return 0;
    }

    for (int i = 2; i < max_n; ++i) {
        if (sieve[i]) {
            continue;
        }

        primes[prime_count++] = i;

        int j = i + i;
        ptrdiff_t byte_stride = (ptrdiff_t)i;
        while (j < max_n) {
            int remaining = max_n - j;
            size_t elems = (size_t)((remaining + i - 1) / i);
            size_t vl = __riscv_vsetvl_e8m1(elems);
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(sieve + j), byte_stride, vone, vl);
            j += (int)(vl * (size_t)i);
        }
    }

    return prime_count;
}
