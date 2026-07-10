/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5074
 * Dataset record id: teacher::codenet_c7374f4d2ca487c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_c7374f4d2ca487c6_simple_seed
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
void sieve_mark_primes(int max, unsigned char *restrict array) {
    if (max > 0) array[0] = 0;
    if (max > 1) array[1] = 0;

    for (int i = 2; i < max; ++i) {
        array[i] = 1;
    }

    for (int i = 2; (long long)i * i < max; ++i) {
        if (array[i]) {
            for (int j = i * 2; j < max; j += i) {
                array[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_primes(int max, unsigned char *restrict array)
{
    if (max > 0) array[0] = 0;
    if (max > 1) array[1] = 0;

    for (int i = 2; i < max; ) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(max - i));
        vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(array + i), v, vl);
        i += (int)vl;
    }

    for (int p = 2; (long long)p * (long long)p < (long long)max; ++p) {
        if (array[p]) {
            int j0 = p * 2;
            if (j0 >= max) continue;

            int count = (max - j0 + p - 1) / p;
            for (int k = 0; k < count; ) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)(count - k));
                vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
                __riscv_vsse8_v_u8m8((uint8_t *)(array + j0 + k * p), p, vz, vl);
                k += (int)vl;
            }
        }
    }
}
