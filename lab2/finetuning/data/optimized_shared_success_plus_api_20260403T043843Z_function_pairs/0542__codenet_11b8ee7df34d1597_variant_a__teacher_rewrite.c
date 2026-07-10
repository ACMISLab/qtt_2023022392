/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0542
 * Dataset record id: teacher::codenet_11b8ee7df34d1597_variant_a::grounded_direct_v1
 * sample_id: codenet_11b8ee7df34d1597_variant_a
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
int selective_stride_reduce(const int *data, int length, int stride, int threshold) {
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int sum = 0;
    while (idx < length) {
        int value = *(data + idx * stride);
        unsigned int mag = (value < 0) ? (unsigned int)(-(value + 1)) + 1U : (unsigned int)value;

        int digits = 1;
        while (mag >= 10U) {
            mag /= 10U;
            digits++;
        }

        if (digits >= threshold) {
            sum += value;
        } else if ((idx & 1) == 0) {
            sum -= value;
        } else {
            sum += value / (digits + 1);
        }

        idx++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int selective_stride_reduce(const int *data, int length, int stride, int threshold)
{
    if (data == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (idx < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - idx));
        const int *base = data + (ptrdiff_t)idx * (ptrdiff_t)stride;
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vsign = __riscv_vsra_vx_i32m1(vvals, 31, vl);
        vuint32m1_t vusign = __riscv_vreinterpret_v_i32m1_u32m1(vsign);
        vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(vvals);
        vmag = __riscv_vxor_vv_u32m1(vmag, vusign, vl);
        vmag = __riscv_vsub_vv_u32m1(vmag, vusign, vl);

        vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t ge10 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 10U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge10, vl), vl);
        vbool32_t ge100 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 100U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge100, vl), vl);
        vbool32_t ge1000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 1000U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge1000, vl), vl);
        vbool32_t ge10000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 10000U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge10000, vl), vl);
        vbool32_t ge100000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 100000U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge100000, vl), vl);
        vbool32_t ge1000000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 1000000U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge1000000, vl), vl);
        vbool32_t ge10000000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 10000000U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge10000000, vl), vl);
        vbool32_t ge100000000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 100000000U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge100000000, vl), vl);
        vbool32_t ge1000000000 =
            __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 1000000000U, vl), vl);
        vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge1000000000, vl), vl);

        vbool32_t ge_threshold =
            __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vdigits, threshold, vl), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vparity = __riscv_vand_vx_u32m1(vid, 1U, vl);
        vbool32_t global_even = __riscv_vmseq_vx_u32m1_b32(vparity, (unsigned int)(idx & 1), vl);

        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vvals, 0, vl);
        vint32m1_t vdivisor = __riscv_vadd_vx_i32m1(vdigits, 1, vl);
        vint32m1_t vquot = __riscv_vdiv_vv_i32m1(vvals, vdivisor, vl);
        vint32m1_t velse = __riscv_vmerge_vvm_i32m1(vquot, vneg, global_even, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(velse, vvals, ge_threshold, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);
        idx += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
