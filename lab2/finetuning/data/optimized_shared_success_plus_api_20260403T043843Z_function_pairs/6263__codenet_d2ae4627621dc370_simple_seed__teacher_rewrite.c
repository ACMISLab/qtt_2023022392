/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6263
 * Dataset record id: teacher::codenet_d2ae4627621dc370_simple_seed::whitelist_strict_v1
 * sample_id: codenet_d2ae4627621dc370_simple_seed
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
void sieve_mark_multiples(_Bool *restrict prime, int n, int i) {
    if (prime[i]) {
        for (int j = i * 2; j <= n; j += i) {
            prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_multiples(_Bool *restrict prime, int n, int i)
{
    if (!prime[i]) {
        return;
    }

    int j = i * 2;
    while (j <= n) {
        size_t remaining = (size_t)((n - j) / i) + 1u;
        size_t vl = __riscv_vsetvl_e8m1(remaining);
        vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vsse8_v_u8m1((uint8_t *)(prime + j), (long)i, v0, vl);

        j += (int)vl * i;
    }
}
