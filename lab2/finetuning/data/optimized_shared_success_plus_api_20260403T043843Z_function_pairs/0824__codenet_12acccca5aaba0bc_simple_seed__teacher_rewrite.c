/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0824
 * Dataset record id: teacher::codenet_12acccca5aaba0bc_simple_seed::grounded_direct_v1
 * sample_id: codenet_12acccca5aaba0bc_simple_seed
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
void mark_multiples(int *arr, int N, int factor) {
    for (int idx = factor * 2; idx <= N; idx += factor) {
        int v = arr[idx];
        arr[idx] = v - v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_multiples(int *arr, int N, int factor)
{
    if (factor == 1) {
        for (int i = 2; i <= N; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(arr + i), vz, vl);
            i += (int)vl;
        }
        return;
    }

    int idx = factor * 2;
    if (idx > N) {
        return;
    }

    int count = (N - idx) / factor + 1;
    int *p = arr + idx;
    long stride_bytes = (long)factor * (long)sizeof(int32_t);

    while (count > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)p, stride_bytes, vz, vl);
        p += (int)vl * factor;
        count -= (int)vl;
    }
}
