/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5351
 * Dataset record id: teacher::codenet_d4f5137f1e42ba7a_simple_seed::grounded_direct_v1
 * sample_id: codenet_d4f5137f1e42ba7a_simple_seed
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
int simple_seed_sieve(int n, int *restrict is_prime, int *restrict prime) {
    int p = 0;
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[p++] = i;
            for (int j = 2 * i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_sieve(int n, int *restrict is_prime, int *restrict prime)
{
    int p = 0;
    if (n < 2) return 0;

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            prime[p++] = i;

            long stride_bytes = (long)i * (long)sizeof(int);
            int j = i + i;
            if (j > n) continue;

            for (; j <= n; ) {
                int remaining = (n - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j), stride_bytes, vz, vl);
                j += (int)vl * i;
            }
        }
    }

    return p;
}
