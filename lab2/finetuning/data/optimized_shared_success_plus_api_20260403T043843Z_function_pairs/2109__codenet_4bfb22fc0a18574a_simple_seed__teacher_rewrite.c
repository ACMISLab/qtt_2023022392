/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2109
 * Dataset record id: teacher::codenet_4bfb22fc0a18574a_simple_seed::grounded_direct_v1
 * sample_id: codenet_4bfb22fc0a18574a_simple_seed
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
void sieve_flags(int N, int *restrict p) {
    for (int i = 0; i < N; ++i) {
        p[i] = 1;
    }
    if (N > 0) p[0] = 0;
    if (N > 1) p[1] = 0;
    for (int i = 2; i * i < N; ++i) {
        if (p[i]) {
            for (int j = 2; i * j < N; ++j) {
                p[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_flags(int N, int *restrict p)
{
    if (N <= 0) {
        return;
    }

    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)p + i, vone, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (N > 1) {
        p[1] = 0;
    }

    for (int x = 2; x * x < N; ++x) {
        if (!p[x]) {
            continue;
        }

        int max_j = (N - 1) / x;
        int count = max_j - 1;
        if (count <= 0) {
            continue;
        }

        int32_t *ptr = (int32_t *)p + (ptrdiff_t)x * (ptrdiff_t)2;
        ptrdiff_t stride_bytes =
            (ptrdiff_t)x * (ptrdiff_t)sizeof(int32_t);
        size_t remaining = (size_t)count;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(ptr, stride_bytes, vzero, vl);
            ptr += (ptrdiff_t)vl * (ptrdiff_t)x;
            remaining -= vl;
        }
    }
}
