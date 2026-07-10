/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4334
 * Dataset record id: teacher::codenet_a5da76f25ffd6439_simple_seed::grounded_direct_v1
 * sample_id: codenet_a5da76f25ffd6439_simple_seed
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
void InitSimple(int *d, int max_v, int inf, int *t, int *m) {
    *t = inf;
    *m = 0;
    for (int k = 0; k < max_v * max_v; ++k) {
        d[k] = (k % (max_v + 1) == 0) ? 0 : inf;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

void InitSimple(int *d, int max_v, int inf, int *t, int *m)
{
    *t = inf;
    *m = 0;

    int n = max_v * max_v;
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1(d + i, __riscv_vmv_v_x_i32m1((int32_t)inf, vl), vl);
        i += (int)vl;
    }

    int step = max_v + 1;
    if (step == 0) {
        return;
    }
    if (step < 0) {
        step = -step;
    }

    int count = (n + step - 1) / step;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    int k = 0;
    while (k < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        __riscv_vsse32_v_i32m1(d + (ptrdiff_t)k * step, byte_stride,
                              __riscv_vmv_v_x_i32m1(0, vl), vl);
        k += (int)vl;
    }
}
