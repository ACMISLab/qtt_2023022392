/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5586
 * Dataset record id: teacher::codenet_dfec9fe49645bf90_simple_seed::grounded_direct_v1
 * sample_id: codenet_dfec9fe49645bf90_simple_seed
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
void prime(int max, int *restrict p) {
    for (int i = 0; i <= 2 * max; ++i) {
        p[i] = 1;
    }
    for (int i = 2; i <= max; ++i) {
        int keep = (p[i] != 0);
        for (int j = i + i; j <= 2 * max; j += i) {
            p[j] = keep ? 0 : p[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime(int max, int *restrict p)
{
    int limit = 2 * max;
    if (limit < 0) {
        return;
    }

    int i0 = 0;
    while (i0 <= limit) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i0 + 1));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(p + i0), vone, vl);
        i0 += (int)vl;
    }

    for (int i = 2; i <= max; ++i) {
        if (p[i] == 0) {
            continue;
        }
        int j = i + i;
        const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
        while (j <= limit) {
            int remaining = limit - j;
            size_t count = (size_t)(remaining / i + 1);
            size_t vl = __riscv_vsetvl_e32m1(count);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(p + j), stride_bytes, vzero, vl);
            j += (int)(vl * (size_t)i);
        }
    }
}
