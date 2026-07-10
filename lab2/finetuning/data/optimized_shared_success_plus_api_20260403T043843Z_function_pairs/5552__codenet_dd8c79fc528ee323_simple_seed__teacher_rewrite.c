/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5552
 * Dataset record id: teacher::codenet_dd8c79fc528ee323_simple_seed::grounded_direct_v1
 * sample_id: codenet_dd8c79fc528ee323_simple_seed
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
void simple_sieve(unsigned char *restrict primes, int n_max) {
    for (int i = 0; i < n_max; ++i) {
        primes[i] = 1;
    }

    if (n_max > 0) primes[0] = 0;
    if (n_max > 1) primes[1] = 0;

    for (int i = 2; i < n_max; ++i) {
        if (primes[i]) {
            for (int j = i + i; j < n_max; j += i) {
                primes[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_sieve(unsigned char *restrict primes, int n_max)
{
    if (n_max <= 0) return;

    for (int i = 0; i < n_max; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n_max - i));
        const vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(primes + i), vone, vl);
        i += (int)vl;
    }

    primes[0] = 0;
    if (n_max > 1) primes[1] = 0;

    for (int p = 2; p < n_max; ++p) {
        if (primes[p]) {
            const ptrdiff_t stride = (ptrdiff_t)p;
            int j = p + p;
            while (j < n_max) {
                const size_t remaining = (size_t)(n_max - j);
                const size_t count = (remaining + (size_t)p - 1) / (size_t)p;
                const size_t vl = __riscv_vsetvl_e8m1(count);
                const vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(primes + j), stride, vzero, vl);
                j += (int)(vl * (size_t)p);
            }
        }
    }
}
