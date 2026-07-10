/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2348
 * Dataset record id: teacher::codenet_5556f26e5685ec19_variant_a::grounded_direct_v1
 * sample_id: codenet_5556f26e5685ec19_variant_a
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
long long conditional_stride_blend(const int *src, int *dst, int len, int stride, int limit_low, int limit_high) {
    long long sum = 0;
    int prev;

    if (len <= 0 || stride <= 0) {
        return 0;
    }

    prev = src[0];
    for (int i = 0; i < len; ++i) {
        int idx = i * stride;
        int cur = src[idx];
        int next = (i + 1 < len) ? src[(i + 1) * stride] : cur;
        int delta = next - prev;
        int out = cur;

        if (cur < limit_low) {
            out = limit_low + delta / 2;
        } else if (cur > limit_high) {
            out = limit_high - delta / 2;
        } else if ((i & 1) == 0 && delta > 0) {
            out = cur + delta;
        }

        dst[idx] = out;
        sum += out;
        prev = cur;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long conditional_stride_blend(const int *src, int *dst, int len, int stride, int limit_low, int limit_high)
{
    if (len <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int prev_fill = src[0];
    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)len - i);

        const int32_t *base_src = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32m1_t vcur = __riscv_vlse32_v_i32m1(base_src, byte_stride, vl);

        size_t next_i = i + vl;
        int right_fill = src[(ptrdiff_t)((next_i < (size_t)len) ? next_i : (size_t)len - 1) * (ptrdiff_t)stride];
        int next_prev_fill = src[(ptrdiff_t)(i + vl - 1) * (ptrdiff_t)stride];

        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vcur, prev_fill, vl);
        vint32m1_t vnext = __riscv_vslide1down_vx_i32m1(vcur, right_fill, vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vnext, vprev, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vdelta, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vodd, 0, vl);
        vbool32_t m_corr = __riscv_vmand_mm_b32(m_neg, m_odd, vl);
        vint32m1_t vdelta_adj = __riscv_vadd_vx_i32m1_m(m_corr, vdelta, 1, vl);
        vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdelta_adj, 1, vl);

        vint32m1_t vout = vcur;
        vint32m1_t vout_low = __riscv_vadd_vx_i32m1(vhalf, limit_low, vl);
        vint32m1_t vout_high = __riscv_vrsub_vx_i32m1(vhalf, limit_high, vl);
        vint32m1_t vout_add = __riscv_vadd_vv_i32m1(vcur, vdelta, vl);

        vbool32_t m_low = __riscv_vmslt_vx_i32m1_b32(vcur, limit_low, vl);
        vbool32_t m_high = __riscv_vmsgt_vx_i32m1_b32(vcur, limit_high, vl);
        vbool32_t m_not_low = __riscv_vmnot_m_b32(m_low, vl);
        vbool32_t m_high_eff = __riscv_vmand_mm_b32(m_high, m_not_low, vl);
        vbool32_t m_not_high = __riscv_vmnot_m_b32(m_high, vl);
        vbool32_t m_mid = __riscv_vmand_mm_b32(m_not_low, m_not_high, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vgi = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vgi, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
        vbool32_t m_delta_pos = __riscv_vmsgt_vx_i32m1_b32(vdelta, 0, vl);

        vbool32_t m_add = __riscv_vmand_mm_b32(m_mid, m_even, vl);
        m_add = __riscv_vmand_mm_b32(m_add, m_delta_pos, vl);

        vout = __riscv_vmerge_vvm_i32m1(vout, vout_low, m_low, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vout_high, m_high_eff, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vout_add, m_add, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(dst + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vout, vl);

        vint64m2_t vout64 = __riscv_vsext_vf2_i64m2(vout, vl);
        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, vout64, vl);

        prev_fill = next_prev_fill;
        i += vl;
    }

    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
    int64_t sum64 = 0;
    __riscv_vse64_v_i64m1(&sum64, red, 1);
    return (long long)sum64;
}
