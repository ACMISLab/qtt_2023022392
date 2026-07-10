/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6659
 * Dataset record id: teacher::codenet_0a969fc5fa1be238_simple_seed::grounded_direct_v1
 * sample_id: codenet_0a969fc5fa1be238_simple_seed
 * split: val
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
void sieve_mark_composites(unsigned char *restrict prime, int max) {
    for (int i = 2; i * i < max; ++i) {
        if (prime[i]) {
            for (int j = i * i; j < max; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(unsigned char *restrict prime, int max)
{
    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)max; ++i) {
        if (!prime[i]) {
            continue;
        }

        int step = i;
        int j = i * i;

        while (j < max) {
            size_t remaining = (size_t)((max - j + step - 1) / step);
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vsse8_v_u8m8((uint8_t *)(prime + j), (ptrdiff_t)step, vz, vl);
            j += (int)(vl * (size_t)step);
        }
    }
}
