/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5882
 * Dataset record id: teacher::codenet_f82e687a9fce5a77_simple_seed::grounded_direct_v1
 * sample_id: codenet_f82e687a9fce5a77_simple_seed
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
void sieve_mark_composites(_Bool *restrict prime, int n) {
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
void sieve_mark_composites(_Bool *restrict prime, int n)
{
    for (int i = 2; i < n; ++i) {
        if (prime[i]) {
            int j = i + i;
            long long remaining =
                ((long long)(n - j) + (long long)i - 1LL) / (long long)i;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(prime + j), (long)i, vzero, vl);
                j += (int)(vl * (size_t)i);
                remaining -= (long long)vl;
            }
        }
    }
}
