/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3919
 * Dataset record id: teacher::codenet_95d741168b528b67_simple_seed::grounded_direct_v1
 * sample_id: codenet_95d741168b528b67_simple_seed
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
void mark_composites_simple(_Bool *restrict isprime, int C) {
    if (C > 0) isprime[0] = 0;
    if (C > 1) isprime[1] = 0;

    for (int i = 2; i < C; ++i) {
        int active = isprime[i] != 0;
        int limit = (C - 1) / i;
        for (int j = 2; j <= limit; ++j) {
            int idx = i * j;
            isprime[idx] = active ? 0 : isprime[idx];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites_simple(_Bool *restrict isprime, int C)
{
    if (C > 0) isprime[0] = 0;
    if (C > 1) isprime[1] = 0;

    uint8_t *base_u8 = (uint8_t *)(void *)isprime;

    for (int i = 2; i < C; ++i) {
        if (!isprime[i]) {
            continue;
        }

        int limit = (C - 1) / i;
        int j = 2;

        while (j <= limit) {
            size_t remaining = (size_t)(limit - j + 1);
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);

            __riscv_vsse8_v_u8m1(
                base_u8 + (ptrdiff_t)i * (ptrdiff_t)j,
                (ptrdiff_t)i,
                vzero,
                vl
            );

            j += (int)vl;
        }
    }
}
