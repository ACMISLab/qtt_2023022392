/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5870
 * Dataset record id: teacher::codenet_f70edb3927fa1c96_simple_seed::grounded_direct_v1
 * sample_id: codenet_f70edb3927fa1c96_simple_seed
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
void mark_primes_sieve(int *isprime, int max) {
    if (max >= 0) isprime[0] = 0;
    if (max >= 1) isprime[1] = 0;

    for (int i = 2; i < max + 1; i++) {
        if (isprime[i]) {
            for (int j = i * 2; j < max + 1; j += i) {
                isprime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes_sieve(int *isprime, int max)
{
    if (max >= 0) isprime[0] = 0;
    if (max >= 1) isprime[1] = 0;

    int limit = max + 1;

    for (int i = 2; i < limit; ++i) {
        if (isprime[i]) {
            int j = i * 2;
            if (j >= limit) {
                continue;
            }

            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (j < limit) {
                int count = (max - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(isprime + j), stride, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
