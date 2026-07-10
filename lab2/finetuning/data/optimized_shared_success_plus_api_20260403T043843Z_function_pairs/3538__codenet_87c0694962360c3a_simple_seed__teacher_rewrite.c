/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3538
 * Dataset record id: teacher::codenet_87c0694962360c3a_simple_seed::grounded_direct_v1
 * sample_id: codenet_87c0694962360c3a_simple_seed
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
int count_primes_sieve(int n, int *restrict prime, int *restrict is_prime) {
    int p = 0;
    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[p++] = i;
            for (int j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_sieve(int n, int *restrict prime, int *restrict is_prime)
{
    int p = 0;
    if (n < 0) return 0;

    const int limit = n + 1;

    {
        int i = 0;
        while (i < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
            vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), v1, vl);
            i += (int)vl;
        }
    }

    is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;

    for (int x = 2; x <= n; ++x) {
        if (is_prime[x]) {
            prime[p++] = x;
            const int start = x + x;
            if (start <= n) {
                int remaining = (n - start) / x + 1;
                int32_t *base = (int32_t *)(is_prime + start);
                ptrdiff_t stride = (ptrdiff_t)x * (ptrdiff_t)sizeof(int32_t);

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1(base, stride, v0, vl);
                    base += (ptrdiff_t)vl * (ptrdiff_t)x;
                    remaining -= (int)vl;
                }
            }
        }
    }
    return p;
}
