/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3678
 * Dataset record id: teacher::codenet_8ce0ddc330d04664_variant_a::grounded_direct_v1
 * sample_id: codenet_8ce0ddc330d04664_variant_a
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
int remap_stride_reduce(const int *pair_a, const int *pair_b, int pair_count,
                        const int *src, int n, int stride,
                        int *dst_index, long long *reduced_sum) {
    if (!pair_a || !pair_b || !src || !dst_index || !reduced_sum ||
        n <= 0 || stride <= 0 || pair_count < 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        int pos = i;
        for (int j = 0; j < pair_count; ++j) {
            if (pos == pair_a[j]) {
                pos = pair_b[j];
            } else if (pos == pair_b[j]) {
                pos = pair_a[j];
            }
        }
        dst_index[i] = (pos >= 0 && pos < n) ? pos : -1;
    }

    long long acc = 0;
    for (int i = 0; i < n; ++i) {
        int pos = dst_index[i];
        if (pos < 0) {
            continue;
        }

        int current = src[i * stride];
        int mapped = src[pos * stride];

        if (mapped > current) {
            acc += (long long)(mapped - current);
        } else if ((i & 1) == 0) {
            acc += mapped;
        } else {
            acc -= current;
        }
    }

    *reduced_sum = acc;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int remap_stride_reduce(const int *pair_a, const int *pair_b, int pair_count,
                        const int *src, int n, int stride,
                        int *dst_index, long long *reduced_sum)
{
    if (!pair_a || !pair_b || !src || !dst_index || !reduced_sum ||
        n <= 0 || stride <= 0 || pair_count < 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        dst_index[i] = i;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t pos = __riscv_vle32_v_i32m1((const int32_t *)(dst_index + i), vl);

        for (int j = 0; j < pair_count; ++j) {
            vint32m1_t orig = pos;
            vbool32_t is_a = __riscv_vmseq_vx_i32m1_b32(orig, pair_a[j], vl);
            vbool32_t is_b = __riscv_vmseq_vx_i32m1_b32(orig, pair_b[j], vl);
            pos = __riscv_vmerge_vxm_i32m1(orig, pair_b[j], is_a, vl);
            pos = __riscv_vmerge_vxm_i32m1(pos, pair_a[j], is_b, vl);
        }

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(pos, 0, vl);
        pos = __riscv_vmerge_vxm_i32m1(pos, -1, neg, vl);
        vbool32_t ge_n = __riscv_vmsge_vx_i32m1_b32(pos, n, vl);
        pos = __riscv_vmerge_vxm_i32m1(pos, -1, ge_n, vl);

        __riscv_vse32_v_i32m1((int32_t *)(dst_index + i), pos, vl);
        i += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vid_lsb = __riscv_vand_vx_u32m1(vid, 1u, vl);
    vbool32_t lane_even = __riscv_vmseq_vx_u32m1_b32(vid_lsb, 0u, vl);
    vbool32_t lane_odd = __riscv_vmsne_vx_u32m1_b32(vid_lsb, 0u, vl);

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    uint32_t stride_bytes = (uint32_t)stride * (uint32_t)sizeof(int32_t);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t off_cur = __riscv_vmul_vx_u32m1(idx, stride_bytes, vl);
        vint32m1_t cur = __riscv_vloxei32_v_i32m1((const int32_t *)src, off_cur, vl);

        vuint32m1_t pos_u = __riscv_vle32_v_u32m1((const uint32_t *)(dst_index + i), vl);
        vbool32_t invalid = __riscv_vmsgeu_vx_u32m1_b32(pos_u, (uint32_t)n, vl);
        vuint32m1_t pos_safe = __riscv_vmerge_vxm_u32m1(pos_u, 0u, invalid, vl);
        vuint32m1_t off_map = __riscv_vmul_vx_u32m1(pos_safe, stride_bytes, vl);
        vint32m1_t mapped = __riscv_vloxei32_v_i32m1((const int32_t *)src, off_map, vl);

        vbool32_t odd_idx = (i & 1) ? lane_even : lane_odd;
        vint32m1_t neg_cur = __riscv_vsub_vv_i32m1(vzero32, cur, vl);
        vint32m1_t term_base = __riscv_vmerge_vvm_i32m1(mapped, neg_cur, odd_idx, vl);

        vbool32_t gt = __riscv_vmsgt_vv_i32m1_b32(mapped, cur, vl);
        vint32m1_t diff = __riscv_vsub_vv_i32m1(mapped, cur, vl);
        vint32m1_t term = __riscv_vmerge_vvm_i32m1(term_base, diff, gt, vl);
        term = __riscv_vmerge_vxm_i32m1(term, 0, invalid, vl);

        vint64m2_t term64 = __riscv_vsext_vf2_i64m2(term, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, term64, vl);
    }

    int remaining = n - i;
    if (remaining) {
        int tail_base = n - (int)vl;
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (uint32_t)tail_base, vl);
        vuint32m1_t off_cur = __riscv_vmul_vx_u32m1(idx, stride_bytes, vl);
        vint32m1_t cur = __riscv_vloxei32_v_i32m1((const int32_t *)src, off_cur, vl);

        vuint32m1_t pos_u = __riscv_vle32_v_u32m1((const uint32_t *)(dst_index + tail_base), vl);

        uint32_t thresh = (uint32_t)(vl - (size_t)remaining);
        vbool32_t ign = __riscv_vmsltu_vx_u32m1_b32(vid, thresh, vl);
        pos_u = __riscv_vmerge_vxm_u32m1(pos_u, (uint32_t)n, ign, vl);

        vbool32_t invalid = __riscv_vmsgeu_vx_u32m1_b32(pos_u, (uint32_t)n, vl);
        vuint32m1_t pos_safe = __riscv_vmerge_vxm_u32m1(pos_u, 0u, invalid, vl);
        vuint32m1_t off_map = __riscv_vmul_vx_u32m1(pos_safe, stride_bytes, vl);
        vint32m1_t mapped = __riscv_vloxei32_v_i32m1((const int32_t *)src, off_map, vl);

        vbool32_t odd_idx = (tail_base & 1) ? lane_even : lane_odd;
        vint32m1_t neg_cur = __riscv_vsub_vv_i32m1(vzero32, cur, vl);
        vint32m1_t term_base = __riscv_vmerge_vvm_i32m1(mapped, neg_cur, odd_idx, vl);

        vbool32_t gt = __riscv_vmsgt_vv_i32m1_b32(mapped, cur, vl);
        vint32m1_t diff = __riscv_vsub_vv_i32m1(mapped, cur, vl);
        vint32m1_t term = __riscv_vmerge_vvm_i32m1(term_base, diff, gt, vl);
        term = __riscv_vmerge_vxm_i32m1(term, 0, invalid, vl);

        vint64m2_t term64 = __riscv_vsext_vf2_i64m2(term, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, term64, vl);
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vl);
    int64_t out = 0;
    __riscv_vse64_v_i64m1(&out, vred, 1);
    *reduced_sum = (long long)out;
    return 0;
}
