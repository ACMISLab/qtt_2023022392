/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4936
 * Dataset record id: teacher::codenet_c1399f521cc85c32_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1399f521cc85c32_simple_seed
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
void clear_factor_multiples(int *arr, int max, int factor) {
    for (int idx = factor + factor; idx <= max; idx += factor) {
        int v = arr[idx];
        arr[idx] = v - v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_factor_multiples(int *arr, int max, int factor)
{
    if (factor == 1) {
        int i = 2;
        if (i > max) {
            return;
        }
        while (i <= max) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(arr + i), vz, vl);
            i += (int)vl;
        }
        return;
    }

    int idx = factor + factor;
    if (idx > max) {
        return;
    }

    int count = (max - idx) / factor + 1;
    ptrdiff_t stride_bytes = (ptrdiff_t)factor * (ptrdiff_t)sizeof(int);
    int *p = arr + idx;
    while (count > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(p, stride_bytes, vzero, vl);
        p += (ptrdiff_t)factor * (ptrdiff_t)vl;
        count -= (int)vl;
    }
}
