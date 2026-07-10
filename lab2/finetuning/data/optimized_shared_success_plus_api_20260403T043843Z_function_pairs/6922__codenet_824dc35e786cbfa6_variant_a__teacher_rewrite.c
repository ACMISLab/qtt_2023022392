/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6922
 * Dataset record id: teacher::codenet_824dc35e786cbfa6_variant_a::grounded_direct_v1
 * sample_id: codenet_824dc35e786cbfa6_variant_a
 * split: val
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
int count_and_clip_strided(const int *src, int *dst, int length, int stride, int clip, int *abs_accum) {
    int nonzero_count = 0;
    int accum = 0;
    int idx = 0;

    if (length <= 0 || stride <= 0) {
        if (abs_accum) {
            *abs_accum = 0;
        }
        return 0;
    }

    for (int i = 0; i < length; ++i, idx += stride) {
        int v = src[idx];
        if (v != 0) {
            int out = v;
            nonzero_count++;
            accum += (v >= 0) ? v : -v;

            if (out > clip) {
                out = clip;
            } else if (out < -clip) {
                out = -clip;
            } else if ((i & 1) && out < 0) {
                out = -out;
            }

            dst[idx] = out;
        } else {
            dst[idx] = 0;
        }
    }

    if (abs_accum) {
        *abs_accum = accum;
    }
    return nonzero_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_and_clip_strided(const int *src, int *dst, int length, int stride, int clip, int *abs_accum)
{
    int nonzero_count = 0;
    int accum = 0;

    if (length <= 0 || stride <= 0) {
        if (abs_accum) {
            *abs_accum = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)((long)stride * (long)sizeof(int));
    int neg_clip = -clip;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc_abs = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc_cnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0, idx = 0; i < length;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        vint32m1_t vin;
        if (stride == 1) {
            vin = __riscv_vle32_v_i32m1(src + idx, vl);
        } else {
            vin = __riscv_vlse32_v_i32m1(src + idx, byte_stride, vl);
        }

        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vin, 0, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vin, 0, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vin, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vin, vneg, mneg, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vabs_nz = __riscv_vmerge_vvm_i32m1(vzero, vabs, mnz, vl);
        vacc_abs = __riscv_vadd_vv_i32m1(vacc_abs, vabs_nz, vl);

        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vcnt_add = __riscv_vmerge_vvm_i32m1(vzero, vone, mnz, vl);
        vacc_cnt = __riscv_vadd_vv_i32m1(vacc_cnt, vcnt_add, vl);

        vint32m1_t vout = vin;
        vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vin, clip, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, clip, mgt, vl);

        vbool32_t mlt_raw = __riscv_vmslt_vx_i32m1_b32(vin, neg_clip, vl);
        vbool32_t mlt = __riscv_vmand_mm_b32(mlt_raw, __riscv_vmnot_m_b32(mgt, vl), vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, neg_clip, mlt, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vi = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(vi, 1, vl), 0, vl);

        vbool32_t minrange = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(mgt, vl), __riscv_vmnot_m_b32(mlt, vl), vl);
        vbool32_t mflip = __riscv_vmand_mm_b32(minrange, __riscv_vmand_mm_b32(modd, __riscv_vmslt_vx_i32m1_b32(vout, 0, vl), vl), vl);
        mflip = __riscv_vmand_mm_b32(mflip, mnz, vl);

        vint32m1_t vout_neg = __riscv_vneg_v_i32m1(vout, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vout_neg, mflip, vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 0, __riscv_vmnot_m_b32(mnz, vl), vl);

        if (stride == 1) {
            __riscv_vse32_v_i32m1(dst + idx, vout, vl);
        } else {
            __riscv_vsse32_v_i32m1(dst + idx, byte_stride, vout, vl);
        }

        i += (int)vl;
        idx += (int)vl * stride;
    }

    vint32m1_t vzero_max = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc_abs, vzero_max, vlmax);
    accum = __riscv_vmv_x_s_i32m1_i32(vsum);

    vint32m1_t vcnt = __riscv_vredsum_vs_i32m1_i32m1(vacc_cnt, vzero_max, vlmax);
    nonzero_count = __riscv_vmv_x_s_i32m1_i32(vcnt);

    if (abs_accum) {
        *abs_accum = accum;
    }
    return nonzero_count;
}
