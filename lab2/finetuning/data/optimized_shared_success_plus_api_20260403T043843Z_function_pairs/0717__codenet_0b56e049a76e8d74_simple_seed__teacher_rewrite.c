/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0717
 * Dataset record id: teacher::codenet_0b56e049a76e8d74_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b56e049a76e8d74_simple_seed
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
void mark_prime_candidates(int max, unsigned char *restrict prime) {
    for (int i = 0; i < max; ++i) {
        prime[i] = 1;
    }

    if (max > 0) prime[0] = 0;
    if (max > 1) prime[1] = 0;

    for (int i = 2; i < max; ++i) {
        for (int j = 2 * i; j < max; j += i) {
            prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidates(int max, unsigned char *restrict prime)
{
    if (max > 0) {
        int idx = 0;
        while (idx < max) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(max - idx));
            vuint8m1_t ones = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(prime + idx), ones, vl);
            idx += (int)vl;
        }
    }

    if (max > 0) prime[0] = 0;
    if (max > 1) prime[1] = 0;

    for (int p = 2; p < max; ++p) {
        int j = p + p;
        while (j < max) {
            size_t max_elems = (size_t)((max - j + p - 1) / p);
            size_t vl = __riscv_vsetvl_e8m1(max_elems);
            vuint8m1_t zeros = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(prime + j), (ptrdiff_t)p, zeros, vl);
            j += (int)(vl * (size_t)p);
        }
    }
}
