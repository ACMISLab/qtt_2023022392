/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2903
 * Dataset record id: teacher::codenet_6b1c2ba08ec7775a_variant_a::grounded_direct_v1
 * sample_id: codenet_6b1c2ba08ec7775a_variant_a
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
int reverse_stride_filter_accumulate(const int *src, int n, int stride, int threshold, int *dst) {
    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    int i = n - 1;
    int out_idx = 0;
    int acc = 0;

    while (i >= 0) {
        const int *p = src + i * stride;
        int v = *p;

        if ((v & 1) == 0) {
            v -= threshold;
        } else if (v > threshold) {
            v = threshold;
        } else {
            v += threshold;
        }

        dst[out_idx] = v;
        acc += v;

        --i;
        ++out_idx;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_filter_accumulate(const int *src, int n, int stride, int threshold, int *dst)
{
    if (!src || !dst || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t neg_byte_stride = -byte_stride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int out_idx = 0;
    while (out_idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - out_idx));
        const int32_t *base =
            (const int32_t *)(src + (ptrdiff_t)(n - 1 - out_idx) * (ptrdiff_t)stride);

        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, neg_byte_stride, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(vs, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);

        // Default odd-case result: v + threshold.
        vint32m1_t vres = __riscv_vadd_vx_i32m1(vs, threshold, vl);

        // Odd lanes with v > threshold: clamp to threshold.
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, threshold, vl);
        vbool32_t m_gt_odd = __riscv_vmand_mm_b32(m_gt, m_odd, vl);
        vres = __riscv_vmerge_vxm_i32m1(vres, threshold, m_gt_odd, vl);

        // Even lanes: v - threshold.
        vint32m1_t veven = __riscv_vsub_vx_i32m1(vs, threshold, vl);
        vres = __riscv_vmerge_vvm_i32m1(vres, veven, m_even, vl);

        __riscv_vse32_v_i32m1((int32_t *)(dst + out_idx), vres, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vres, vl);

        out_idx += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
