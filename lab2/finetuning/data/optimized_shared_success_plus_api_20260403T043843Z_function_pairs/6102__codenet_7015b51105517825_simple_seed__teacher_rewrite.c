/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6102
 * Dataset record id: teacher::codenet_7015b51105517825_simple_seed::whitelist_strict_v1
 * sample_id: codenet_7015b51105517825_simple_seed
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
void sieve_clear_composites(int n, _Bool *restrict prime) {
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;
    for (int i = 2; i < n; ++i) {
        if (prime[i]) {
            for (int j = i + i; j < n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_clear_composites(int n, _Bool *restrict prime)
{
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;
    for (int i = 2; i < n; ++i) {
        if (prime[i]) {
            int max_k = (n - 1) / i;
            if (max_k < 2) continue;
            uint8_t *p = (uint8_t *)prime + (size_t)(2 * i);
            int remaining = max_k - 1;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(p, i, vzero, vl);
                p += vl * (size_t)i;
                remaining -= (int)vl;
            }
        }
    }
}
