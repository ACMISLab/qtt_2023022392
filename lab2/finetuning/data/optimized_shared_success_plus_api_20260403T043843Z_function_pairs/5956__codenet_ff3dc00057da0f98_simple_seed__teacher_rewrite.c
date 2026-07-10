/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5956
 * Dataset record id: teacher::codenet_ff3dc00057da0f98_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff3dc00057da0f98_simple_seed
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
void sieve_mark_composites(int LIM, _Bool *restrict p) {
    p[0] = 0;
    p[1] = 0;
    for (int i = 4; i < LIM; i += 2) {
        p[i] = 0;
    }
    for (int i = 3; i < LIM; i += 2) {
        int j0 = p[i] ? (i * 2) : LIM;
        for (int j = j0; j < LIM; j += i) {
            p[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(int LIM, _Bool *restrict p)
{
    p[0] = 0;
    p[1] = 0;

    if (LIM > 4) {
        int idx = 4;
        size_t remaining = (size_t)((LIM - idx + 1) / 2);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)p + idx, (ptrdiff_t)2, vz, vl);
            idx += (int)(2 * (int)vl);
            remaining -= vl;
        }
    }

    for (int i = 3; i < LIM; i += 2) {
        int j0 = p[i] ? (i << 1) : LIM;
        if (j0 >= LIM) continue;

        size_t j = (size_t)j0;
        size_t limit = (size_t)LIM;
        size_t step = (size_t)i;

        size_t remaining = (limit - j + step - 1) / step;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)p + j, (ptrdiff_t)i, vz, vl);
            j += step * vl;
            remaining -= vl;
        }
    }
}
