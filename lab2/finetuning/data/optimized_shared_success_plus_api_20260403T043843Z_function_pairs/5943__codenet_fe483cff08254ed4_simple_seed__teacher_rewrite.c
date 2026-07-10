/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5943
 * Dataset record id: teacher::codenet_fe483cff08254ed4_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe483cff08254ed4_simple_seed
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
void simple_seed(int max, int *restrict is_Prime) {
    for (int i = 4; i < max; i += 2) {
        is_Prime[i] = 0;
    }
    for (int i = 3; i * i < max; i += 2) {
        int active = is_Prime[i];
        for (int j = 2 * i; j < max; j += i) {
            is_Prime[j] = active ? 0 : is_Prime[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int max, int *restrict is_Prime)
{
    int32_t *p = (int32_t *)is_Prime;

    for (int i = 4; i < max; ) {
        const int remaining = (max - i + 1) / 2;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(p + i, (ptrdiff_t)(2 * (int)sizeof(int32_t)), vzero, vl);

        i += (int)(2 * vl);
    }

    for (int i = 3; i * i < max; i += 2) {
        const int active = is_Prime[i];
        if (!active) continue;

        for (int j = 2 * i; j < max; ) {
            const int remaining = (max - j + i - 1) / i;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(p + j, (ptrdiff_t)(i * (int)sizeof(int32_t)), vzero, vl);

            j += (int)vl * i;
        }
    }
}
