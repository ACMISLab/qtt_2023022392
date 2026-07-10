/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0723
 * Dataset record id: teacher::codenet_0b8e03f412d325a6_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b8e03f412d325a6_simple_seed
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
void sieve_prime_flags(int *restrict prime, int max_p) {
    for (int i = 0; i < max_p; ++i) {
        prime[i] = 1;
    }
    if (max_p > 0) prime[0] = 0;
    if (max_p > 1) prime[1] = 0;

    for (int i = 2; i * i < max_p; ++i) {
        if (prime[i]) {
            for (int j = 2 * i; j < max_p; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_prime_flags(int *restrict prime, int max_p)
{
    if (max_p <= 0) return;

    for (int idx = 0; idx < max_p;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_p - idx));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)prime + idx, vone, vl);
        idx += (int)vl;
    }

    if (max_p > 0) prime[0] = 0;
    if (max_p > 1) prime[1] = 0;

    for (int i = 2; i * i < max_p; ++i) {
        if (prime[i]) {
            const long stride = (long)i * (long)sizeof(int32_t);
            for (int j = 2 * i; j < max_p;) {
                const size_t remaining = (size_t)((max_p - j + i - 1) / i);
                const size_t vl = __riscv_vsetvl_e32m1(remaining);
                const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)prime + j, stride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
