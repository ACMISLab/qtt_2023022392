/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5705
 * Dataset record id: teacher::codenet_e8fbbbfa80c3da6f_simple_seed::grounded_direct_v1
 * sample_id: codenet_e8fbbbfa80c3da6f_simple_seed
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
void sieve_mark_non_primes(int n, int *is_prime) {
    for (int i = 2; i * i <= n; ++i) {
        if (is_prime[i]) {
            int j = i + i;
            while (j <= n) {
                is_prime[j] = 0;
                j = j + i;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_non_primes(int n, int *is_prime)
{
    int32_t *p = (int32_t *)is_prime;

    for (int i = 2; i * i <= n; ++i) {
        if (p[i]) {
            int j = i + i;
            int rem = (n - j) / i + 1;
            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p + j, stride, v0, vl);
                j += (int)((size_t)i * vl);
                rem -= (int)vl;
            }
        }
    }
}
