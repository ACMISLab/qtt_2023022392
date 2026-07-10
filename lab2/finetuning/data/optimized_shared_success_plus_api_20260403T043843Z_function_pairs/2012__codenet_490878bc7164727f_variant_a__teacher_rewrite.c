/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2012
 * Dataset record id: teacher::codenet_490878bc7164727f_variant_a::grounded_direct_v1
 * sample_id: codenet_490878bc7164727f_variant_a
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
unsigned int fuse_packed_bytes_stride_reduce(const unsigned long long *packed,
                                             int packed_count,
                                             unsigned char *accum,
                                             int accum_len,
                                             int stride,
                                             unsigned char gate)
{
    if (packed == 0 || accum == 0 || packed_count <= 0 || accum_len <= 0 || stride <= 0) {
        return 0U;
    }

    unsigned int reduced = 0U;
    for (int i = 0; i < packed_count; ++i) {
        unsigned long long word = packed[i];
        int start = i % stride;

        for (int j = 0; j < 8; ++j) {
            int idx = start + j * stride;
            if (idx >= accum_len) {
                break;
            }

            unsigned char extracted = (unsigned char)((word >> (j * 8)) & 0xFFULL);
            unsigned char *cell = accum + idx;

            if (extracted >= gate) {
                unsigned int v = (unsigned int)(*cell) + (unsigned int)(extracted - gate);
                *cell = (unsigned char)(v > 255U ? 255U : v);
            } else if (*cell > extracted) {
                *cell = (unsigned char)(*cell - ((extracted + 1U) >> 1));
            } else {
                *cell = (unsigned char)((*cell + extracted) >> 1);
            }

            reduced += (unsigned int)(*cell);
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned int fuse_packed_bytes_stride_reduce(const unsigned long long *packed, int packed_count, unsigned char *accum, int accum_len, int stride, unsigned char gate)
{
    if (packed == 0 || accum == 0 || packed_count <= 0 || accum_len <= 0 || stride <= 0) {
        return 0U;
    }

    const size_t vl_acc = __riscv_vsetvl_e32m4(8);
    vuint32m4_t vsum = __riscv_vmv_v_x_u32m4(0, vl_acc);

    for (int i = 0; i < packed_count; ++i) {
        int start = i % stride;
        if (start >= accum_len) {
            continue;
        }

        int remaining = accum_len - start;
        int n = (remaining + stride - 1) / stride;
        if (n > 8) {
            n = 8;
        }
        if (n <= 0) {
            continue;
        }

        size_t vl = __riscv_vsetvl_e8m1((size_t)n);
        vuint8m1_t vext = __riscv_vle8_v_u8m1((const uint8_t *)(packed + i), vl);
        vuint8m1_t vcell = __riscv_vlse8_v_u8m1((const uint8_t *)(accum + start), (ptrdiff_t)stride, vl);

        vbool8_t m_ge = __riscv_vmsgeu_vx_u8m1_b8(vext, gate, vl);
        vbool8_t m_cell_gt = __riscv_vmsgtu_vv_u8m1_b8(vcell, vext, vl);

        vuint8m1_t vdelta = __riscv_vsub_vx_u8m1(vext, gate, vl);
        vuint8m1_t vsat = __riscv_vsaddu_vv_u8m1(vcell, vdelta, vl);

        vuint8m1_t vext1 = __riscv_vadd_vx_u8m1(vext, 1, vl);
        vuint8m1_t vhalf = __riscv_vsrl_vx_u8m1(vext1, 1, vl);
        vuint8m1_t vsub = __riscv_vsub_vv_u8m1(vcell, vhalf, vl);

        vuint16m2_t vwide = __riscv_vwaddu_vv_u16m2(vcell, vext, vl);
        vuint8m1_t vavg = __riscv_vnsrl_wx_u8m1(vwide, 1, vl);

        vuint8m1_t vres = __riscv_vmerge_vvm_u8m1(vavg, vsub, m_cell_gt, vl);
        vres = __riscv_vmerge_vvm_u8m1(vres, vsat, m_ge, vl);

        __riscv_vsse8_v_u8m1((uint8_t *)(accum + start), (ptrdiff_t)stride, vres, vl);

        vuint32m4_t vres32 = __riscv_vzext_vf4_u32m4(vres, vl);
        vsum = __riscv_vadd_vv_u32m4(vsum, vres32, vl);
    }

    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vl_acc);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vsum, vacc, vl_acc);
    return (unsigned int)__riscv_vmv_x_s_u32m1_u32(vred);
}
