/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2803
 * Dataset record id: teacher::codenet_672029c7f3f1aabe_simple_seed::grounded_direct_v1
 * sample_id: codenet_672029c7f3f1aabe_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void clear_multiples(int *isPrime, int limit, int step) {
    if (step <= 0) {
        return;
    }
    for (int j = step * 2; j < limit; j += step) {
        isPrime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_multiples(int *isPrime, int limit, int step)
{
    if (step <= 0) {
        return;
    }

    int start = step + step;
    if (limit <= 0 || start >= limit) {
        return;
    }

    int count = ((limit - 1) - start) / step + 1;
    if (count <= 0) {
        return;
    }

    if (step == 1) {
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(isPrime + start + i), vzero, vl);
            i += (int)vl;
        }
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        int *base = isPrime + (ptrdiff_t)start + (ptrdiff_t)i * (ptrdiff_t)step;
        __riscv_vsse32_v_i32m1((int32_t *)base, byte_stride, vzero, vl);

        i += (int)vl;
    }
}
