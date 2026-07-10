/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7061
 * Dataset record id: teacher::codenet_bd9186373be9d1b0_simple_seed::grounded_direct_v1
 * sample_id: codenet_bd9186373be9d1b0_simple_seed
 * split: val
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
void sieve_mark_non_primes(int N, int *restrict is_prime) {
    if (N > 1) {
        is_prime[1] = 0;
    }
    for (int i = 2; i * i < N; ++i) {
        if (is_prime[i]) {
            for (int k = i * 2; k < N; k += i) {
                is_prime[k] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

void sieve_mark_non_primes(int N, int *restrict is_prime)
{
    if (N > 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)N; ++i) {
        if (is_prime[i]) {
            int k = i * 2;
            const ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

            int32_t *base = (int32_t *)is_prime + k;
            while (k < N) {
                int remaining = N - k;
                size_t avl = (size_t)((remaining + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(base, byte_stride, vz, vl);

                int adv = (int)(vl * (size_t)i);
                k += adv;
                base += adv;
            }
        }
    }
}
