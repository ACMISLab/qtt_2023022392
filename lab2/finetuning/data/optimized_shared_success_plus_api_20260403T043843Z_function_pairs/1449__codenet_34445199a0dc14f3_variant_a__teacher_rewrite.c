/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1449
 * Dataset record id: teacher::codenet_34445199a0dc14f3_variant_a::grounded_direct_v1
 * sample_id: codenet_34445199a0dc14f3_variant_a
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
int rebalance_strided_histogram(int *bins, int len, int stride, int target, int *deviation_prefix)
{
    if (!bins || !deviation_prefix || len <= 0 || stride <= 0)
        return 0;

    int adjusted = 0;
    int running_dev = 0;
    int out = 0;

    for (int i = 0; i < len; i += stride) {
        int *cell = bins + i;
        int diff = *cell - target;

        if (diff > 0) {
            int cut = (diff + 1) / 2;
            *cell -= cut;
            adjusted += cut;
        } else if (diff < 0) {
            int add = (-diff + 1) / 2;
            *cell += add;
            adjusted += add;
        }

        running_dev += *cell - target;
        deviation_prefix[out++] = running_dev;
    }

    return adjusted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_strided_histogram(int *bins, int len, int stride, int target, int *deviation_prefix)
{
    if (!bins || !deviation_prefix || len <= 0 || stride <= 0)
        return 0;

    int adjusted = 0;
    int running_dev = 0;

    int count = (len + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vadj = vzero;

    for (int i = 0; i < count; i += (int)vl) {
        vuint32m1_t vind = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vind, (uint32_t)count, vl);

        int *bins_ptr = bins + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vval = __riscv_vlse32_v_i32m1_m(m_active, (const int32_t *)bins_ptr, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vval, (int32_t)target, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vdiff, 0, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        m_pos = __riscv_vmand_mm_b32(m_pos, m_active, vl);
        m_neg = __riscv_vmand_mm_b32(m_neg, m_active, vl);

        vint32m1_t vcut = __riscv_vsra_vx_i32m1(__riscv_vadd_vx_i32m1(vdiff, 1, vl), 1, vl);
        vint32m1_t vnegdiff = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
        vint32m1_t vadd = __riscv_vsra_vx_i32m1(__riscv_vadd_vx_i32m1(vnegdiff, 1, vl), 1, vl);

        vint32m1_t vnew = vval;
        vnew = __riscv_vmerge_vvm_i32m1(vnew, __riscv_vsub_vv_i32m1(vval, vcut, vl), m_pos, vl);
        vnew = __riscv_vmerge_vvm_i32m1(vnew, __riscv_vadd_vv_i32m1(vval, vadd, vl), m_neg, vl);

        __riscv_vsse32_v_i32m1_m(m_active, (int32_t *)bins_ptr, byte_stride, vnew, vl);

        vint32m1_t vinc = vzero;
        vinc = __riscv_vmerge_vvm_i32m1(vinc, vcut, m_pos, vl);
        vinc = __riscv_vmerge_vvm_i32m1(vinc, vadd, m_neg, vl);
        vadj = __riscv_vadd_vv_i32m1(vadj, vinc, vl);

        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vnew, (int32_t)target, vl);
        vdelta = __riscv_vmerge_vvm_i32m1(vzero, vdelta, m_active, vl);

        vint32m1_t vpref = vdelta;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vmv_v_x_i32m1(0, vl);
            vshift = __riscv_vslideup_vx_i32m1(vshift, vpref, off, vl);
            vpref = __riscv_vadd_vv_i32m1(vpref, vshift, vl);
        }

        vint32m1_t vout = __riscv_vadd_vx_i32m1(vpref, (int32_t)running_dev, vl);
        __riscv_vse32_v_i32m1_m(m_active, (int32_t *)(deviation_prefix + i), vout, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vout, (long)(vl - 1), vl);
        running_dev = __riscv_vmv_x_s_i32m1_i32(vlast);
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vadj, vzero1, vl);
    adjusted = __riscv_vmv_x_s_i32m1_i32(vsum);

    return adjusted;
}
