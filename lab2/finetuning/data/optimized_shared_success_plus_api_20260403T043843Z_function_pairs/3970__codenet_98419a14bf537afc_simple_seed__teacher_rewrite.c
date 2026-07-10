/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3970
 * Dataset record id: teacher::codenet_98419a14bf537afc_simple_seed::grounded_direct_v1
 * sample_id: codenet_98419a14bf537afc_simple_seed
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
int sieve_collect_primes(int n, int *is_prime, int *prime) {
    int prime_count = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[prime_count++] = i;
            for (int j = 2 * i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_collect_primes(int n, int *is_prime, int *prime)
{
    int prime_count = 0;

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[prime_count++] = i;

            int j = i + i;
            if (j <= n) {
                int count = (n - j) / i + 1;
                ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                int k = 0;
                for (; k + (int)vl <= count; k += (int)vl) {
                    __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j + k * i), byte_stride, vzero, vl);
                }
                for (int idx = j + k * i; idx <= n; idx += i) {
                    is_prime[idx] = 0;
                }
            }
        }
    }

    return prime_count;
}
