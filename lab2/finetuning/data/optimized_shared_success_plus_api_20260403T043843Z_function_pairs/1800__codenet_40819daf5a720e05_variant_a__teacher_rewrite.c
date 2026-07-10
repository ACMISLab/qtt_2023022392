/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1800
 * Dataset record id: teacher::codenet_40819daf5a720e05_variant_a::grounded_direct_v1
 * sample_id: codenet_40819daf5a720e05_variant_a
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
int pack_strided_excess_prefix(const int *src, int length, int stride, int baseline, int *packed, int *prefix, int packed_cap) {
    int i = 0;
    int w = 0;
    int running = 0;
    const int *p = src;

    if (!src || !packed || !prefix || length <= 0 || stride <= 0 || packed_cap <= 0) {
        return 0;
    }

    while (i < length) {
        int v = *(p + i * stride);

        if (v > baseline) {
            int excess = v - baseline;
            if (w >= packed_cap) {
                break;
            }
            packed[w] = excess;
            running += excess;
            prefix[w] = running;
            w++;
        } else if ((i & 1) == 0) {
            running += v - baseline;
        }

        i++;
    }

    i = 1;
    while (i < w) {
        if (prefix[i] < prefix[i - 1]) {
            prefix[i] = prefix[i - 1];
        }
        i++;
    }

    return w;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pack_strided_excess_prefix(const int *src, int length, int stride, int baseline, int *packed, int *prefix, int packed_cap)
{
    int i = 0;
    int w = 0;
    int running = 0;

    if (!src || !packed || !prefix || length <= 0 || stride <= 0 || packed_cap <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < length && w < packed_cap) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));

        vint32m1_t vs = __riscv_vlse32_v_i32m1(src + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t diff = __riscv_vsub_vx_i32m1(vs, baseline, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vs, baseline, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vparity = __riscv_vand_vx_u32m1(vid, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vparity, (unsigned)(i & 1), vl);
        vbool32_t m_add = __riscv_vmor_mm_b32(m_gt, m_even, vl);

        vint32m1_t delta = __riscv_vmerge_vxm_i32m1(diff, 0, m_add, vl);

        // Inclusive prefix sum of delta (Hillis-Steele).
        vint32m1_t scan = delta;
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, scan, offset, vl);
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        vint32m1_t vrunning = __riscv_vadd_vx_i32m1(scan, running, vl);

        // Update running for the next block.
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(delta, vzero, vl);
        running += __riscv_vmv_x_s_i32m1_i32(vsum);

        size_t gt_count = __riscv_vcpop_m_b32(m_gt, vl);
        if (gt_count) {
            size_t cap_rem = (size_t)(packed_cap - w);
            size_t store_n = (gt_count < cap_rem) ? gt_count : cap_rem;

            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(diff, m_gt, vl);
            vint32m1_t vpre = __riscv_vcompress_vm_i32m1(vrunning, m_gt, vl);

            __riscv_vse32_v_i32m1((int32_t *)(packed + w), vpack, store_n);
            __riscv_vse32_v_i32m1((int32_t *)(prefix + w), vpre, store_n);
            w += (int)store_n;
        }

        i += (int)vl;
    }

    for (int k = 1; k < w; ++k) {
        if (prefix[k] < prefix[k - 1]) {
            prefix[k] = prefix[k - 1];
        }
    }

    return w;
}
