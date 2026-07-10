/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4457
 * Dataset record id: teacher::codenet_abff9925535d97f0_variant_a::grounded_direct_v1
 * sample_id: codenet_abff9925535d97f0_variant_a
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
int accumulate_clipped_stride(const int *input, int *output, int length, int stride, int clip_min, int clip_max)
{
    if (input == 0 || output == 0 || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int sum = 0;
    int previous = input[0];

    for (int i = 0; i < length; i += stride) {
        int value = *(input + i);

        if (value < clip_min) {
            value = clip_min;
        } else if (value > clip_max) {
            value = clip_max;
        }

        if (value > previous) {
            sum += value - previous;
        } else {
            sum += previous - value;
        }

        if (i + stride < length && input[i + stride] < value) {
            output[i] = (value + input[i + stride]) / 2;
        } else {
            output[i] = value;
        }

        previous = value;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_clipped_stride(const int *input, int *output, int length, int stride, int clip_min, int clip_max)
{
    if (input == 0 || output == 0 || length <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int count = (length + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int previous = input[0];

    int k = 0;
    while (k + 1 < count) {
        int remaining = count - k;
        size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - 1));

        vint32m1_t vraw = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)k * stride, byte_stride, vl);
        vint32m1_t vnext = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)(k + 1) * stride, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vraw, clip_min, vl);
        vint32m1_t vval = __riscv_vmerge_vxm_i32m1(vraw, clip_min, m_lt, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vraw, clip_max, vl);
        vbool32_t m_not_lt = __riscv_vmnot_m_b32(m_lt, vl);
        m_gt = __riscv_vmand_mm_b32(m_gt, m_not_lt, vl);
        vval = __riscv_vmerge_vxm_i32m1(vval, clip_max, m_gt, vl);

        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vval, previous, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vval, vprev, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);

        vbool32_t m_next_lt = __riscv_vmslt_vv_i32m1_b32(vnext, vval, vl);

        vint32m1_t vsum2 = __riscv_vadd_vv_i32m1(vval, vnext, vl);
        vbool32_t m_sum_neg = __riscv_vmslt_vx_i32m1_b32(vsum2, 0, vl);
        vint32m1_t vsum2_bias = __riscv_vadd_vx_i32m1_m(m_sum_neg, vsum2, 1, vl);
        vint32m1_t vavg = __riscv_vsra_vx_i32m1(vsum2_bias, 1, vl);

        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vval, vavg, m_next_lt, vl);
        __riscv_vsse32_v_i32m1(output + (ptrdiff_t)k * stride, byte_stride, vout, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vval, vl - 1, vl);
        previous = __riscv_vmv_x_s_i32m1_i32(vlast);

        k += (int)vl;
    }

    if (k < count) {
        size_t vl = __riscv_vsetvl_e32m1(1);
        vint32m1_t vraw = __riscv_vlse32_v_i32m1(input + (ptrdiff_t)k * stride, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vraw, clip_min, vl);
        vint32m1_t vval = __riscv_vmerge_vxm_i32m1(vraw, clip_min, m_lt, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vraw, clip_max, vl);
        vbool32_t m_not_lt = __riscv_vmnot_m_b32(m_lt, vl);
        m_gt = __riscv_vmand_mm_b32(m_gt, m_not_lt, vl);
        vval = __riscv_vmerge_vxm_i32m1(vval, clip_max, m_gt, vl);

        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vval, previous, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vval, vprev, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);

        __riscv_vsse32_v_i32m1(output + (ptrdiff_t)k * stride, byte_stride, vval, vl);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
