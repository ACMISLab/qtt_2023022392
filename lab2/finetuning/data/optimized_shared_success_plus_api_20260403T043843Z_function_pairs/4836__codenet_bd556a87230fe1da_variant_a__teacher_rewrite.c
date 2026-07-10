/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4836
 * Dataset record id: teacher::codenet_bd556a87230fe1da_variant_a::grounded_direct_v1
 * sample_id: codenet_bd556a87230fe1da_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int strided_clamp_reduce(int *arr, int size, int stride, int low, int high) {
    int acc = 0;
    if (arr == 0 || size <= 0 || stride <= 0) {
        return 0;
    }

    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    for (int i = 0; i < size; i += stride) {
        int v = *(arr + i);
        if (v < low) {
            acc += (low - v);
            *(arr + i) = low;
        } else if (v > high) {
            acc += (v - high);
            *(arr + i) = high;
        } else {
            acc += v;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_clamp_reduce(int *arr, int size, int stride, int low, int high)
{
    if (arr == 0 || size <= 0 || stride <= 0) {
        return 0;
    }

    if (low > high) {
        int t = low;
        low = high;
        high = t;
    }

    int count = (size + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vacc = vzero;

    int i = 0;
    int *base = arr;
    ptrdiff_t elem_step = (ptrdiff_t)stride * (ptrdiff_t)vl;

    for (; i + (int)vl <= count; i += (int)vl, base += elem_step) {
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vs, low, vl);
        vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vs, high, vl);

        vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vs, low, m_lo, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, high, m_hi, vl);

        vint32m1_t vdiff_lo = __riscv_vrsub_vx_i32m1(vs, low, vl);
        vint32m1_t vdiff_hi = __riscv_vsub_vx_i32m1(vs, high, vl);

        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vs, vdiff_lo, m_lo, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdiff_hi, m_hi, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, vout, vl);
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl);
    int acc = __riscv_vmv_x_s_i32m1_i32(vres);

    for (; i < count; ++i) {
        int v = *base;
        if (v < low) {
            acc += (low - v);
            *base = low;
        } else if (v > high) {
            acc += (v - high);
            *base = high;
        } else {
            acc += v;
        }
        base += stride;
    }

    return acc;
}
