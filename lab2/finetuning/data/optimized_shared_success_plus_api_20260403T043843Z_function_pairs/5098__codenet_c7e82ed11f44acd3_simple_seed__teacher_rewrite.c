/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5098
 * Dataset record id: teacher::codenet_c7e82ed11f44acd3_simple_seed::grounded_direct_v1
 * sample_id: codenet_c7e82ed11f44acd3_simple_seed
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
void era(_Bool *restrict array, int max) {
    if (max > 1) {
        array[1] = 0;
    }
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
void era(_Bool *restrict array, int max)
{
    if (max > 1) {
        array[1] = 0;
    }

    if (max <= 2) {
        return;
    }

    uint8_t *restrict a = (uint8_t *restrict)array;

    int i = 2;
    int remaining = max - 2;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8(a + i, vone, vl);
        i += (int)vl;
        remaining -= (int)vl;
    }

    for (int p = 2; (long long)p * (long long)p < (long long)max; ++p) {
        if (a[p]) {
            int j = p + p;
            if (j >= max) {
                continue;
            }

            int count = (max - 1 - j) / p + 1;
            uint8_t *base = a + j;
            ptrdiff_t stride = (ptrdiff_t)p;
            while (count > 0) {
                size_t vl = __riscv_vsetvl_e8m8((size_t)count);
                vuint8m8_t vzero = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
                __riscv_vsse8_v_u8m8(base, stride, vzero, vl);
                base += (ptrdiff_t)vl * stride;
                count -= (int)vl;
            }
        }
    }
}
