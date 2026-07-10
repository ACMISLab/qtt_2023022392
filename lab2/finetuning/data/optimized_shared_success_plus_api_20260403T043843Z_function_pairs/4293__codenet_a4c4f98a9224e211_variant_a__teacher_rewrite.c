/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4293
 * Dataset record id: teacher::codenet_a4c4f98a9224e211_variant_a::grounded_direct_v1
 * sample_id: codenet_a4c4f98a9224e211_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_fp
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
float reduce_strided_band_with_top2(const float *values, int length, int stride, float cutoff, float *max_first, float *max_second)
{
    float top1 = -3.4028235e38f;
    float top2 = -3.4028235e38f;
    float accum = 0.0f;
    int counted = 0;

    if (length <= 0 || stride <= 0 || values == 0 || max_first == 0 || max_second == 0) {
        if (max_first != 0) {
            *max_first = 0.0f;
        }
        if (max_second != 0) {
            *max_second = 0.0f;
        }
        return 0.0f;
    }

    for (int i = 0; i < length; ++i) {
        float v = *(values + i * stride);

        if (v > top1) {
            top2 = top1;
            top1 = v;
        } else if (v > top2) {
            top2 = v;
        }

        if (v >= cutoff) {
            accum += v;
            counted += 1;
        } else {
            accum += 0.25f * v;
        }
    }

    *max_first = top1;
    *max_second = top2;
    return counted > 0 ? (accum / (float)counted) : 0.0f;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float reduce_strided_band_with_top2(const float *values, int length, int stride, float cutoff, float *max_first, float *max_second)
{
    if (length <= 0 || stride <= 0 || values == 0 || max_first == 0 || max_second == 0) {
        if (max_first != 0) {
            *max_first = 0.0f;
        }
        if (max_second != 0) {
            *max_second = 0.0f;
        }
        return 0.0f;
    }

    const float neg_inf = -3.4028235e38f;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(neg_inf, vlmax);

    for (int i = 0; i < length;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const float *base = values + (ptrdiff_t)i * (ptrdiff_t)stride;
        vfloat32m1_t vv = __riscv_vlse32_v_f32m1(base, byte_stride, vl);

        vmax = __riscv_vfmax_vv_f32m1_tu(vmax, vmax, vv, vl);

        vbool32_t m_ge = __riscv_vmfge_vf_f32m1_b32(vv, cutoff, vl);
        vfloat32m1_t vq = __riscv_vfmul_vf_f32m1(vv, 0.25f, vl);
        vfloat32m1_t vterm = __riscv_vmerge_vvm_f32m1(vq, vv, m_ge, vl);
        vsum = __riscv_vfadd_vv_f32m1_tu(vsum, vsum, vterm, vl);

        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero_i, 1, m_ge, vl);
        vcount = __riscv_vadd_vv_i32m1_tu(vcount, vcount, vincr, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);

    vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vrsum = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero_f, vlmax);
    float accum = 0.0f;
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_f32m1(&accum, vrsum, vl1);

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vrcnt = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero_i, vlmax);
    int32_t counted = 0;
    vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&counted, vrcnt, vl1);

    __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(neg_inf, vlmax);
    vfloat32m1_t vrmax = __riscv_vfredmax_vs_f32m1_f32m1(vmax, vinit, vlmax);
    float top1 = __riscv_vfmv_f_s_f32m1_f32(vrmax);

    vfloat32m1_t vmax2 = __riscv_vfmv_v_f_f32m1(neg_inf, vlmax);
    vint32m1_t veqcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < length;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        const float *base = values + (ptrdiff_t)i * (ptrdiff_t)stride;
        vfloat32m1_t vv = __riscv_vlse32_v_f32m1(base, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vv, top1, vl);
        vfloat32m1_t vneg = __riscv_vfmv_v_f_f32m1(neg_inf, vl);
        vfloat32m1_t vsel = __riscv_vmerge_vvm_f32m1(vneg, vv, m_lt, vl);
        vmax2 = __riscv_vfmax_vv_f32m1_tu(vmax2, vmax2, vsel, vl);

        vbool32_t m_eq = __riscv_vmfeq_vf_f32m1_b32(vv, top1, vl);
        vint32m1_t vzero_l = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vincr = __riscv_vmerge_vxm_i32m1(vzero_l, 1, m_eq, vl);
        veqcnt = __riscv_vadd_vv_i32m1_tu(veqcnt, veqcnt, vincr, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vrmax2 = __riscv_vfredmax_vs_f32m1_f32m1(vmax2, vinit, vlmax);
    float top2 = __riscv_vfmv_f_s_f32m1_f32(vrmax2);

    vint32m1_t veqred = __riscv_vredsum_vs_i32m1_i32m1(veqcnt, vzero_i, vlmax);
    int32_t eq_cnt = 0;
    vl1 = __riscv_vsetvl_e32m1((size_t)1);
    __riscv_vse32_v_i32m1(&eq_cnt, veqred, vl1);

    if (eq_cnt >= 2) {
        top2 = top1;
    }

    *max_first = top1;
    *max_second = top2;
    return counted > 0 ? (accum / (float)counted) : 0.0f;
}
