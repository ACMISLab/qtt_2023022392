/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6211
 * Dataset record id: teacher::codenet_ab92eb078a68bcab_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ab92eb078a68bcab_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int collect_primes_simple(int n, int *is_prime, int *p) {
    int sum = 0;
    for (int i = 2; i <= 2 * n; ++i) {
        if (is_prime[i] == 1) {
            p[sum++] = i;
        }
        for (int j = i + i; j <= 2 * n; j += i) {
            is_prime[j] = 0;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_primes_simple(int n, int *is_prime, int *p)
{
    int sum = 0;
    int limit = 2 * n;

    for (int i = 2; i <= limit; ++i) {
        if (is_prime[i] == 1) {
            p[sum++] = i;
        }

        int base = i + i;
        if (base > limit) {
            continue;
        }

        ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
        while (base <= limit) {
            int remaining = limit - base;
            int count = remaining / i + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(is_prime + base), stride, v0, vl);
            base += i * (int)vl;
        }
    }

    return sum;
}
