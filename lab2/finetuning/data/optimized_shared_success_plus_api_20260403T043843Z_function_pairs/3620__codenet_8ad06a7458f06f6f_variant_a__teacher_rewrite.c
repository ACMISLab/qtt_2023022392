/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3620
 * Dataset record id: teacher::codenet_8ad06a7458f06f6f_variant_a::grounded_direct_v1
 * sample_id: codenet_8ad06a7458f06f6f_variant_a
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
unsigned long long strided_conditional_product(const int *arr, int n, int stride, int clamp_min, int clamp_max) {
    if (arr == 0 || n <= 0 || stride <= 0 || clamp_min > clamp_max) {
        return 0ULL;
    }

    unsigned long long acc = 1ULL;
    int idx = 0;

    while (idx < n) {
        int v = arr[idx];

        if (v < clamp_min) {
            idx += stride;
            continue;
        }
        if (v > clamp_max) {
            v = clamp_max;
        }

        if ((idx & 1) == 0) {
            acc *= (unsigned long long)(v + 1);
        } else {
            acc *= (unsigned long long)v;
        }

        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long strided_conditional_product(const int *arr, int n, int stride, int clamp_min, int clamp_max)
{
    if (arr == 0 || n <= 0 || stride <= 0 || clamp_min > clamp_max) {
        return 0ULL;
    }

    unsigned long long acc = 1ULL;
    const int total_steps = (n + stride - 1) / stride;
    if (total_steps <= 0) {
        return 1ULL;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)total_steps);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vbool32_t m_lane0 = __riscv_vmsltu_vx_u32m1_b32(vid, 1, vlmax);
    vint64m2_t vprod = __riscv_vmv_v_x_i64m2(1, vlmax);

    const int stride_is_odd = stride & 1;
    vuint32m1_t lane_parity = __riscv_vand_vx_u32m1(vid, 1u, vlmax);

    int step = 0;
    while (step < total_steps) {
        const unsigned int remaining = (unsigned int)(total_steps - step);
        const unsigned int lane_count = remaining < (unsigned int)vlmax ? remaining : (unsigned int)vlmax;
        const vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, lane_count, vlmax);

        const int *base = arr + (ptrdiff_t)step * (ptrdiff_t)stride;
        const vint32m1_t v = __riscv_vlse32_v_i32m1_m(mvalid, base, byte_stride, vlmax);

        const vbool32_t mskip = __riscv_vmslt_vx_i32m1_b32(v, clamp_min, vlmax);
        const vbool32_t muse = __riscv_vmand_mm_b32(mvalid, __riscv_vmnot_m_b32(mskip, vlmax), vlmax);

        const vint32m1_t vclamp = __riscv_vmin_vx_i32m1(v, clamp_max, vlmax);
        const vint32m1_t vplus1 = __riscv_vadd_vx_i32m1(vclamp, 1, vlmax);

        vint32m1_t vfactor = __riscv_vmv_v_x_i32m1(1, vlmax);
        if (!stride_is_odd) {
            vfactor = __riscv_vmerge_vvm_i32m1(vfactor, vplus1, muse, vlmax);
        } else {
            const unsigned int step_parity = (unsigned int)(step & 1);
            const vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(lane_parity, step_parity, vlmax);
            const vbool32_t meven_use = __riscv_vmand_mm_b32(muse, meven, vlmax);
            const vbool32_t modd_use =
                __riscv_vmand_mm_b32(muse, __riscv_vmnot_m_b32(meven, vlmax), vlmax);
            vfactor = __riscv_vmerge_vvm_i32m1(vfactor, vplus1, meven_use, vlmax);
            vfactor = __riscv_vmerge_vvm_i32m1(vfactor, vclamp, modd_use, vlmax);
        }

        const vint64m2_t vfactor64 = __riscv_vsext_vf2_i64m2(vfactor, vlmax);
        vprod = __riscv_vmul_vv_i64m2(vprod, vfactor64, vlmax);
        step += (int)vlmax;
    }

    for (size_t shift = 1; shift < vlmax; ++shift) {
        const vint64m2_t vsh = __riscv_vslidedown_vx_i64m2(vprod, shift, vlmax);
        vprod = __riscv_vmul_vv_i64m2_m(m_lane0, vprod, vsh, vlmax);
    }

    int64_t out = 0;
    __riscv_vse64_v_i64m2(&out, vprod, 1);
    acc = (unsigned long long)out;
    return acc;
}
