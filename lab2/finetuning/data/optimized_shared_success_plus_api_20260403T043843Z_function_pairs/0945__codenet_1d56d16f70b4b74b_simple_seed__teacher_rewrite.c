/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0945
 * Dataset record id: teacher::codenet_1d56d16f70b4b74b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1d56d16f70b4b74b_simple_seed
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
void simple_seed(int *eratos, int max) {
    for (int i = 0; i < max; ++i) {
        eratos[i] = 1;
    }
    if (max > 1) {
        eratos[1] = 0;
    }
    for (int i = 2; i < max; ++i) {
        if (eratos[i]) {
            for (int j = 2; i * j < max; ++j) {
                eratos[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *eratos, int max)
{
    int i = 0;
    int32_t *dst = (int32_t *)eratos;

    for (; i < max; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(dst + i, vone, vl);
        i += (int)vl;
    }

    if (max > 1) {
        eratos[1] = 0;
    }

    for (int p = 2; p < max; ++p) {
        if (dst[p]) {
            int idx = p + p;
            if (idx < max) {
                ptrdiff_t stride = (ptrdiff_t)p * (ptrdiff_t)sizeof(int32_t);
                for (; idx < max; ) {
                    size_t remaining = ((size_t)max - (size_t)idx + (size_t)p - 1) / (size_t)p;
                    size_t vl = __riscv_vsetvl_e32m1(remaining);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1(dst + idx, stride, vzero, vl);
                    idx += (int)(vl * (size_t)p);
                }
            }
        }
    }
}
