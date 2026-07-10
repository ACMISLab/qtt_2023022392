/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4149
 * Dataset record id: teacher::codenet_9f58bdfae7a6a1cd_simple_seed::grounded_direct_v1
 * sample_id: codenet_9f58bdfae7a6a1cd_simple_seed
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
int sieve(int n, int *is_prime, int *prime) {
    int i, j, count = 0;
    for (i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;

    for (i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[count++] = i;
            for (j = 2 * i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve(int n, int *is_prime, int *prime)
{
    int count = 0;

    if (n >= 0) {
        int i = 0;
        const int len = n + 1;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), vone, vl);
            i += (int)vl;
        }
        is_prime[0] = 0;
        if (n >= 1) is_prime[1] = 0;
    }

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[count++] = i;
            int j = i + i;
            if (j <= n) {
                const ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
                while (j <= n) {
                    size_t remaining = (size_t)((n - j) / i + 1);
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j), byte_stride, vzero, vl);
                    j += (int)(vl * (size_t)i);
                }
            }
        }
    }
    return count;
}
