/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3524
 * Dataset record id: teacher::codenet_86e3207b9d719f48_simple_seed::grounded_direct_v1
 * sample_id: codenet_86e3207b9d719f48_simple_seed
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
void init_prime_flags(_Bool *restrict prime, int max_p) {
    for (int i = 0; i < max_p; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    prime[1] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_prime_flags(_Bool *restrict prime, int max_p)
{
    uint8_t *p = (uint8_t *)(void *)prime;
    int i = 0;
    while (i < max_p) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(max_p - i));
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8(p + i, vone, vl);
        i += (int)vl;
    }

    prime[0] = 0;
    prime[1] = 0;
}
