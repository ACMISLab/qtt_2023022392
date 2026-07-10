/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3424
 * Dataset record id: teacher::codenet_81fe976190b58966_simple_seed::grounded_direct_v1
 * sample_id: codenet_81fe976190b58966_simple_seed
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
void sieve_clear_multiples_step(unsigned char *isPrime, int max_n, int factor) {
    if (factor < 2) {
        return;
    }
    for (int j = factor + factor; j < max_n; j += factor) {
        unsigned char cur = isPrime[j];
        isPrime[j] = (unsigned char)(cur - cur);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_clear_multiples_step(unsigned char *isPrime, int max_n, int factor)
{
    if (factor < 2) {
        return;
    }

    int j = factor + factor;
    if (j >= max_n) {
        return;
    }

    uint8_t *base = (uint8_t *)isPrime;
    ptrdiff_t stride = (ptrdiff_t)factor;
    size_t factor_z = (size_t)factor;

    while (j < max_n) {
        size_t remaining = (size_t)(max_n - j);
        size_t avl = (remaining + factor_z - 1) / factor_z;
        size_t vl = __riscv_vsetvl_e8m1(avl);

        vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
        __riscv_vsse8_v_u8m1(base + j, stride, vzero, vl);

        j += (int)(vl * factor_z);
    }
}
