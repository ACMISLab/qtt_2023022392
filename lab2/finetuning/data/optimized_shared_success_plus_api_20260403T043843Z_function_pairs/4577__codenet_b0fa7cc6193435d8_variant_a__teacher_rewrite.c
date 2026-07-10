/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4577
 * Dataset record id: teacher::codenet_b0fa7cc6193435d8_variant_a::grounded_direct_v1
 * sample_id: codenet_b0fa7cc6193435d8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int strided_clip_copy_reduce(const int *src, int *dst, int n, int stride, int low, int high) {
    int i;
    int sum = 0;

    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = *(src + idx);

        if (v < low) {
            v = low;
        } else if (v > high) {
            v = high;
        }

        *(dst + idx) = v;
        sum += v;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_clip_copy_reduce(const int *src, int *dst, int n, int stride, int low, int high)
{
    if (n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vlow = __riscv_vmv_v_x_i32m1((int32_t)low, vl);
    vint32m1_t vhigh = __riscv_vmv_v_x_i32m1((int32_t)high, vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        const int32_t *sp = (const int32_t *)(src + (ptrdiff_t)i * stride);
        int32_t *dp = (int32_t *)(dst + (ptrdiff_t)i * stride);

        vint32m1_t v = __riscv_vlse32_v_i32m1(sp, byte_stride, vl);

        vbool32_t m_low = __riscv_vmslt_vx_i32m1_b32(v, (int32_t)low, vl);
        vbool32_t m_high0 = __riscv_vmsgt_vx_i32m1_b32(v, (int32_t)high, vl);
        vbool32_t m_high = __riscv_vmand_mm_b32(m_high0, __riscv_vmnot_m_b32(m_low, vl), vl);

        v = __riscv_vmerge_vvm_i32m1(v, vlow, m_low, vl);
        v = __riscv_vmerge_vvm_i32m1(v, vhigh, m_high, vl);

        __riscv_vsse32_v_i32m1(dp, byte_stride, v, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    int sum = __riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < n; ++i) {
        int idx = i * stride;
        int v = src[idx];
        if (v < low) {
            v = low;
        } else if (v > high) {
            v = high;
        }
        dst[idx] = v;
        sum += v;
    }

    return sum;
}
