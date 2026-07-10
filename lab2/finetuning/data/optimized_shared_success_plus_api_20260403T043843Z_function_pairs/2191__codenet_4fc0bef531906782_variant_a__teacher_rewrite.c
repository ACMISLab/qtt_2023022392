/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2191
 * Dataset record id: teacher::codenet_4fc0bef531906782_variant_a::grounded_direct_v1
 * sample_id: codenet_4fc0bef531906782_variant_a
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
int build_stride_event_prefix(const int *src, int count, int stride, int rise_threshold, int *prefix, long long *event_energy) {
    if (src == 0 || prefix == 0 || event_energy == 0 || count <= 0 || stride <= 0) {
        return -1;
    }

    int running = 0;
    long long energy = 0;
    int prev = src[0];

    for (int i = 0; i < count; ++i) {
        const int *p = src + i * stride;
        int cur = *p;
        int delta = cur - prev;
        int event = 0;

        if (i == 0) {
            if (cur > rise_threshold) {
                event = 1;
            }
        } else {
            if (delta > rise_threshold || (cur < 0 && prev >= 0)) {
                event = 1;
            }
        }

        if (event) {
            int mag = delta >= 0 ? delta : -delta;
            running += 1;
            energy += (long long)mag * (i + 1);
        }

        prefix[i] = running;
        prev = cur;
    }

    *event_energy = energy;
    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_stride_event_prefix(const int *src,
                              int count,
                              int stride,
                              int rise_threshold,
                              int *prefix,
                              long long *event_energy)
{
    if (src == 0 || prefix == 0 || event_energy == 0 || count <= 0 || stride <= 0) {
        return -1;
    }

    int running = 0;
    int prev = src[0];

    if (prev > rise_threshold) {
        running = 1;
    }
    prefix[0] = running;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t venergy = __riscv_vmv_v_x_i64m2(0, vlmax);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    for (int i = 1; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev, vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vcur, vprev, vl);

        vbool32_t m_delta = __riscv_vmsgt_vx_i32m1_b32(vdelta, rise_threshold, vl);
        vbool32_t m_cur_neg = __riscv_vmslt_vx_i32m1_b32(vcur, 0, vl);
        vbool32_t m_prev_neg = __riscv_vmslt_vx_i32m1_b32(vprev, 0, vl);
        vbool32_t m_prev_nonneg = __riscv_vmnot_m_b32(m_prev_neg, vl);
        vbool32_t m_sign = __riscv_vmand_mm_b32(m_cur_neg, m_prev_nonneg, vl);

        vbool32_t m_event = __riscv_vmor_mm_b32(m_delta, m_sign, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero, 1, m_event, vl);

        vint32m1_t vpref = vflag;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t vsh = __riscv_vslideup_vx_i32m1(vzero, vpref, shift, vl);
            vpref = __riscv_vadd_vv_i32m1(vpref, vsh, vl);
        }

        vint32m1_t vrun = __riscv_vadd_vx_i32m1(vpref, running, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix + i), vrun, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vpref, (size_t)(vl - 1), vl);
        running += __riscv_vmv_x_s_i32m1_i32(vlast);

        vint32m1_t sign = __riscv_vsra_vx_i32m1(vdelta, 31, vl);
        vint32m1_t vabs = __riscv_vxor_vv_i32m1(vdelta, sign, vl);
        vabs = __riscv_vsub_vv_i32m1(vabs, sign, vl);
        vabs = __riscv_vmul_vv_i32m1(vabs, vflag, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + 1), vl);
        vint32m1_t vweight = __riscv_vreinterpret_v_u32m1_i32m1(vid);

        venergy = __riscv_vwmacc_vv_i64m2(venergy, vabs, vweight, vl);

        vint32m1_t vcur_last = __riscv_vslidedown_vx_i32m1(vcur, (size_t)(vl - 1), vl);
        prev = __riscv_vmv_x_s_i32m1_i32(vcur_last);

        i += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(venergy, vzero64, vlmax);
    long long energy = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

    *event_energy = energy;
    return running;
}
