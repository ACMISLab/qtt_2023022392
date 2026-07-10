/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5422
 * Dataset record id: teacher::codenet_d7e0426c1893e9a2_variant_a::grounded_direct_v1
 * sample_id: codenet_d7e0426c1893e9a2_variant_a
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
int collect_strided_updates(const int *src, int n, int stride, int pivot, int *dst, int *prefix)
{
    if (src == 0 || dst == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int out = 0;
    int running = 0;

    for (int i = 0; i < n; ++i) {
        int value = src[i * stride];
        if (value >= pivot) {
            int kept = value - pivot;
            dst[out] = kept;
            running += kept;
            prefix[out] = running;
            ++out;
        } else if ((i & 1) == 0) {
            int adjusted = pivot - value;
            dst[out] = adjusted;
            running += adjusted;
            prefix[out] = running;
            ++out;
        }
    }

    dst[out] = 0;
    prefix[out] = running;
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_updates(const int *src, int n, int stride, int pivot, int *dst, int *prefix)
{
    if (src == 0 || dst == 0 || prefix == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int out = 0;
    int running = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int *base = src + (ptrdiff_t)i * (ptrdiff_t)stride;
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vs, pivot, vl);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);

        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vs, pivot, vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vindex, 1u, vl);
        vint32m1_t vpar_i = __riscv_vreinterpret_v_u32m1_i32m1(vpar);
        vbool32_t meven = __riscv_vmseq_vx_i32m1_b32(vpar_i, 0, vl);
        vbool32_t keep = __riscv_vmor_mm_b32(mge, meven, vl);

        unsigned long out_cnt = __riscv_vcpop_m_b32(keep, vl);
        vint32m1_t packed = __riscv_vcompress_vm_i32m1(vabs, keep, vl);

        size_t out_vl = __riscv_vsetvl_e32m1((size_t)out_cnt);
        __riscv_vse32_v_i32m1(dst + out, packed, out_vl);

        vint32m1_t vsum = packed;
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, out_vl);
        for (size_t off = 1; off < out_vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vsum, off, out_vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vshift, out_vl);
        }

        vint32m1_t vprefix = __riscv_vadd_vx_i32m1(vsum, running, out_vl);
        __riscv_vse32_v_i32m1(prefix + out, vprefix, out_vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vprefix, out_vl - 1u, out_vl);
        running = __riscv_vmv_x_s_i32m1_i32(vlast);

        out += (int)out_cnt;
        i += (int)vl;
    }

    dst[out] = 0;
    prefix[out] = running;
    return out;
}
