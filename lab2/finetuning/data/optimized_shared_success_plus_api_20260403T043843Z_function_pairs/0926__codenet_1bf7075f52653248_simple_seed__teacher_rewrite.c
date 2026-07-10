/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0926
 * Dataset record id: teacher::codenet_1bf7075f52653248_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bf7075f52653248_simple_seed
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
void warshall_floyd_init(int *d, int v, int inf) {
    for (int idx = 0; idx < v * v; idx++) {
        int r = idx / v;
        int c = idx % v;
        d[idx] = (r == c) ? 0 : inf;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void warshall_floyd_init(int *d, int v, int inf)
{
    int n = v * v;
    int i = 0;

    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vfill = __riscv_vmv_v_x_i32m8((int32_t)inf, vl);
        __riscv_vse32_v_i32m8((int32_t *)(d + i), vfill, vl);
        i += (int)vl;
    }

    ptrdiff_t stride = (ptrdiff_t)(v + 1) * (ptrdiff_t)sizeof(int32_t);
    int32_t *diag = (int32_t *)d;
    for (int k = 0; k < v; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(v - k));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(diag, stride, vzero, vl);
        diag += (ptrdiff_t)vl * (ptrdiff_t)(v + 1);
        k += (int)vl;
    }
}
