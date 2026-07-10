/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2241
 * Dataset record id: teacher::codenet_510f3f7ed93fa8fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_510f3f7ed93fa8fd_simple_seed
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
void set(int n, int max, int *v) {
    if (n <= 0) {
        return;
    }
    for (int i = n * 2; i < max; i += n) {
        v[i] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void set(int n, int max, int *v)
{
    if (n <= 0) {
        return;
    }

    int start = n * 2;
    if (start >= max) {
        return;
    }

    int count = (max - 1 - start) / n + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);
    int32_t *p = (int32_t *)v + start;

    int remaining = count;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vsse32_v_i32m1(p, byte_stride, ones, vl);
        p += (ptrdiff_t)vl * (ptrdiff_t)n;
        remaining -= (int)vl;
    }
}
