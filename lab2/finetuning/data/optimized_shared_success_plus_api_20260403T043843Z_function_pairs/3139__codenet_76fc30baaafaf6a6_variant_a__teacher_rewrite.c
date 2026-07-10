/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3139
 * Dataset record id: teacher::codenet_76fc30baaafaf6a6_variant_a::grounded_direct_v1
 * sample_id: codenet_76fc30baaafaf6a6_variant_a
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
int filtered_digit_stride_sum(const int *data, int length, int stride, int min_digits) {
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (min_digits < 1) {
        min_digits = 1;
    }

    int idx = 0;
    int step = 0;
    int sum = 0;

    while (idx < length) {
        int value = *(data + idx);
        unsigned int mag = (value < 0)
            ? (unsigned int)(-(value + 1)) + 1u
            : (unsigned int)value;

        int digits = 1;
        while (mag >= 10u) {
            mag /= 10u;
            digits++;
        }

        if (digits >= min_digits) {
            sum += value;
        } else if ((step & 1) == 0) {
            sum -= digits;
        }

        idx += stride;
        step++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filtered_digit_stride_sum(const int *data, int length, int stride, int min_digits)
{
    if (data == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (min_digits < 1) {
        min_digits = 1;
    }

    int count = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int processed = 0;
    int sum_tail = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vint_max = __riscv_vmv_v_x_i32m1(2147483647, vlmax);

    while (processed + (int)vlmax <= count) {
        const int *base = data + (ptrdiff_t)processed * (ptrdiff_t)stride;
        vint32m1_t vs;
        if (stride == 1) {
            vs = __riscv_vle32_v_i32m1(base, vlmax);
        } else {
            vs = __riscv_vlse32_v_i32m1(base, byte_stride, vlmax);
        }

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vlmax);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vs, vlmax);
        vint32m1_t md = __riscv_vmerge_vxm_i32m1(vzero, -1, mneg, vlmax);
        vint32m1_t vx = __riscv_vxor_vv_i32m1(vs, vneg, vlmax);
        vx = __riscv_vand_vv_i32m1(vx, md, vlmax);
        vint32m1_t vmag = __riscv_vxor_vv_i32m1(vs, vx, vlmax);

        vbool32_t mmin = __riscv_vmslt_vx_i32m1_b32(vmag, 0, vlmax);
        vint32m1_t mdmin = __riscv_vmerge_vxm_i32m1(vzero, -1, mmin, vlmax);
        vint32m1_t vfix = __riscv_vxor_vv_i32m1(vmag, vint_max, vlmax);
        vfix = __riscv_vand_vv_i32m1(vfix, mdmin, vlmax);
        vmag = __riscv_vxor_vv_i32m1(vmag, vfix, vlmax);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vlmax);
        {
            vbool32_t m = __riscv_vmsge_vx_i32m1_b32(vmag, 10, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 100, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 1000, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 10000, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 100000, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 1000000, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 10000000, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 100000000, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
            m = __riscv_vmsge_vx_i32m1_b32(vmag, 1000000000, vlmax);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, m, vlmax), vlmax);
        }

        vbool32_t mkeep = __riscv_vmsge_vx_i32m1_b32(vdigits, min_digits, vlmax);
        vbool32_t msmall = __riscv_vmslt_vx_i32m1_b32(vdigits, min_digits, vlmax);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (unsigned)processed, vlmax);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vstep, 1u, vlmax);
        vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vlmax);

        vint32m1_t keep_bits = __riscv_vmerge_vxm_i32m1(vzero, -1, mkeep, vlmax);
        vint32m1_t small_bits = __riscv_vmerge_vxm_i32m1(vzero, -1, msmall, vlmax);
        vint32m1_t even_bits = __riscv_vmerge_vxm_i32m1(vzero, -1, meven, vlmax);

        vint32m1_t vadd = __riscv_vand_vv_i32m1(vs, keep_bits, vlmax);
        vint32m1_t vsub = __riscv_vand_vv_i32m1(vdigits, small_bits, vlmax);
        vsub = __riscv_vand_vv_i32m1(vsub, even_bits, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, __riscv_vsub_vv_i32m1(vadd, vsub, vlmax), vlmax);

        processed += (int)vlmax;
    }

    for (; processed < count; ++processed) {
        int value = data[(ptrdiff_t)processed * (ptrdiff_t)stride];
        unsigned int mag = (value < 0) ? (unsigned int)(-(value + 1)) + 1u : (unsigned int)value;
        int digits = 1;
        while (mag >= 10u) {
            mag /= 10u;
            digits++;
        }

        if (digits >= min_digits) {
            sum_tail += value;
        } else if ((processed & 1) == 0) {
            sum_tail -= digits;
        }
    }

    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum = __riscv_vmv_x_s_i32m1_i32(vres);
    return sum + sum_tail;
}
