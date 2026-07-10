/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3594
 * Dataset record id: teacher::codenet_8a10e1c2b14bcb99_simple_seed::grounded_direct_v1
 * sample_id: codenet_8a10e1c2b14bcb99_simple_seed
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
void sieve_mark_composites(unsigned char *restrict prime, int max_p) {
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
void sieve_mark_composites(unsigned char *restrict prime, int max_p)
{
    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)max_p; ++i) {
        if (prime[i]) {
            int j = i + i;
            if (j >= max_p) continue;

            int remaining = (max_p - 1 - j) / i + 1;
            unsigned char *base = prime + j;
            ptrdiff_t stride = (ptrdiff_t)i;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                __riscv_vsse8_v_u8m1((uint8_t *)base, stride,
                                     __riscv_vmv_v_x_u8m1((uint8_t)0, vl), vl);
                base += (ptrdiff_t)vl * stride;
                remaining -= (int)vl;
            }
        }
    }
}
