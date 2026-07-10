/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0969
 * Dataset record id: teacher::codenet_200b02e2d5afccd4_simple_seed::grounded_direct_v1
 * sample_id: codenet_200b02e2d5afccd4_simple_seed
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
void sieve_mark_simple(int *restrict p, int max) {
    for (int i = 0; i < max; ++i) {
        p[i] = 1;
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
void sieve_mark_simple(int *restrict p, int max)
{
    int32_t *p32 = (int32_t *)p;

    for (int i = 0; i < max; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p32 + i, vone, vl);
        i += (int)vl;
    }

    for (int i = 2; i * i < max; ++i) {
        if (p[i]) {
            int j = i * 2;
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j < max) {
                int remaining = max - j;
                size_t count = (size_t)((remaining + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p32 + j, byte_stride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
