/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7232
 * Dataset record id: teacher::codenet_0649c9e8e9d2f282_simple_seed::grounded_direct_v1
 * sample_id: codenet_0649c9e8e9d2f282_simple_seed
 * split: test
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
void simple_seed_sieve(_Bool *restrict p, int max) {
    for (int i = 0; i < max; ++i) {
        p[i] = (i >= 2);
    }
    for (int i = 2; i * i < max; ++i) {
        if (p[i]) {
            for (int j = i * 2; j < max; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_sieve(_Bool *restrict p, int max)
{
    if (max <= 0) return;

    uint8_t *restrict pb = (uint8_t *)p;

    pb[0] = 0;
    if (max > 1) pb[1] = 0;

    int idx = 2;
    while (idx < max) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max - idx));
        vuint8m1_t v1 = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1(pb + idx, v1, vl);
        idx += (int)vl;
    }

    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)max; ++i) {
        if (pb[i]) {
            int j = i + i;
            if (j >= max) continue;

            size_t count = (size_t)((max - 1 - j) / i + 1);
            ptrdiff_t stride = (ptrdiff_t)i;

            while (count) {
                size_t vl = __riscv_vsetvl_e8m1(count);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(pb + j, stride, vz, vl);
                j += (int)vl * i;
                count -= vl;
            }
        }
    }
}
