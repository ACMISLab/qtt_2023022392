/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6437
 * Dataset record id: teacher::codenet_371ce03e144f8faf_variant_a::spill_safe_v1
 * sample_id: codenet_371ce03e144f8faf_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_retry_fission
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
int sum_positive_stride(const int *arr, int n, int stride)
{
    int i = 0;
    int s = 0;
    if (stride <= 0)
    {
        return 0;
    }
    while (i < n)
    {
        int v = *(arr + i);
        if (v > 0)
        {
            s += v;
        }
        i += stride;
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_positive_stride(const int *arr, int n, int stride)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    if (stride <= 0) {
        return 0;
    }
    if (n <= 0) {
        return 0;
    }

    const int32_t *base = (const int32_t *)arr;
    const int64_t nn = (int64_t)n;
    const int64_t ss = (int64_t)stride;
    const int count = (stride == 1) ? n : (int)((nn + ss - 1) / ss);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;

    if (stride == 1) {
        int k = 0;
        while (k < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            vint32m1_t vs = __riscv_vle32_v_i32m1(base + k, vl);
            vint32m1_t vpos = __riscv_vmax_vx_i32m1(vs, 0, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vpos, vl);
            k += (int)vl;
        }
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
        return (int)__riscv_vmv_x_s_i32m1_i32(vred);
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base + (ptrdiff_t)k * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vpos = __riscv_vmax_vx_i32m1(vs, 0, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vpos, vl);
        k += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
