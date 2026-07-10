/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1530
 * Dataset record id: teacher::codenet_369112389bd410ca_variant_a::grounded_direct_v1
 * sample_id: codenet_369112389bd410ca_variant_a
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
int mark_stride_and_reduce(const int *values, int n, int stride, int threshold, int *flags, int *prefix_count)
{
    int i;
    int hits = 0;
    int score = 0;

    if (!values || !flags || !prefix_count || n <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        flags[i] = 0;
        prefix_count[i] = 0;
    }

    for (i = 0; i < n; ++i) {
        int idx = i * stride;
        int v = values[idx];

        if (v >= threshold) {
            flags[i] = 1;
            hits += 1;
            score += (v - threshold);
        } else if (hits > 0) {
            score -= (threshold - v);
        }

        prefix_count[i] = hits;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_stride_and_reduce(const int *values, int n, int stride, int threshold, int *flags, int *prefix_count)
{
    int hits = 0;
    int score = 0;

    if (!values || !flags || !prefix_count || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix_count + i), vz, vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vscore_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        int base_hits = hits;

        vint32m1_t vs = __riscv_vlse32_v_i32m1((const int32_t *)(values + i * stride), byte_stride, vl);
        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(vs, threshold, vl);
        vbool32_t ge_mask = __riscv_vmsgt_vx_i32m1_b32(vdelta, -1, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, ge_mask, vl);

        __riscv_vse32_v_i32m1((int32_t *)(flags + i), vflags, vl);

        vint32m1_t vprefix = vflags;
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vprefix, offset, vl);
            vprefix = __riscv_vadd_vv_i32m1(vprefix, vshift, vl);
        }

        vprefix = __riscv_vadd_vx_i32m1(vprefix, base_hits, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix_count + i), vprefix, vl);

        vint32m1_t vscore_chunk;
        if (base_hits != 0) {
            vscore_chunk = vdelta;
        } else {
            long first = __riscv_vfirst_m_b32(ge_mask, vl);
            if (first < 0) {
                vscore_chunk = vzero;
            } else {
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vbool32_t before = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)first, vl);
                vscore_chunk = __riscv_vmerge_vxm_i32m1(vdelta, 0, before, vl);
            }
        }

        vscore_acc = __riscv_vadd_vv_i32m1(vscore_acc, vscore_chunk, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vprefix, vl - 1, vl);
        hits = (int)__riscv_vmv_x_s_i32m1_i32(vlast);

        i += (int)vl;
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vscore_acc, vinit, vlmax);
    score = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    return score;
}
