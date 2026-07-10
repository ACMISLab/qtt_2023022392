/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0503
 * Dataset record id: teacher::codenet_0ebe8e1cf206fbe1_variant_a::grounded_direct_v1
 * sample_id: codenet_0ebe8e1cf206fbe1_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reverse_stride_threshold_accumulate(const int *src, int *dst, int n, int stride, int threshold)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int acc = 0;
    for (int i = 0; i < n; ++i) {
        int v = src[(n - 1 - i) * stride];
        if (v > threshold) {
            dst[i] = v - threshold;
        } else {
            dst[i] = 0;
        }
        acc += dst[i];
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_threshold_accumulate(const int *src, int *dst, int n, int stride, int threshold)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int acc = 0;
    ptrdiff_t byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(int));

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)(n - 1 - i) * (ptrdiff_t)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t decayed = __riscv_vsub_vx_i32m1(vs, threshold, vl);
        vint32m1_t out = __riscv_vmax_vx_i32m1(decayed, 0, vl);

        __riscv_vse32_v_i32m1((int32_t *)(dst + i), out, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(out, vzero, vl);
        acc += __riscv_vmv_x_s_i32m1_i32(vred);

        i += (int)vl;
    }

    return acc;
}
