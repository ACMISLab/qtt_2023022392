/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5984
 * Dataset record id: teacher::codenet_15187f4662c27a49_simple_seed::whitelist_strict_v1
 * sample_id: codenet_15187f4662c27a49_simple_seed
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
void sieve_mark_primes(int n, _Bool *restrict prime) {
    for (int i = 0; i <= n; ++i) {
        prime[i] = 1;
    }

    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (prime[i]) {
            for (int j = i * 2; j <= n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_primes(int n, _Bool *restrict prime)
{
    if (n < 0) {
        return;
    }

    uint8_t *p = (uint8_t *)prime;
    size_t total = (size_t)n + 1u;

    for (size_t idx = 0; idx < total; ) {
        size_t vl = __riscv_vsetvl_e8m8(total - idx);
        vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8(p + idx, v, vl);
        idx += vl;
    }

    p[0] = 0;
    if (n >= 1) {
        p[1] = 0;
    }

    for (int i = 2; i <= n; ++i) {
        if (p[i]) {
            int j = i + i;
            long stride = (long)i;
            while (j <= n) {
                size_t count = (size_t)((n - j) / i) + 1u;
                size_t vl = __riscv_vsetvl_e8m1(count);
                vuint8m1_t v0 = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(p + j, stride, v0, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
