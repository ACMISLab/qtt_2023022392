/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6088
 * Dataset record id: teacher::codenet_607532770e104d23_variant_a::whitelist_strict_v1
 * sample_id: codenet_607532770e104d23_variant_a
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
int accumulate_strided_prefix(const int *values, int n, int stride, int threshold, int *prefix_hits, long long *prefix_weighted) {
    if (!values || !prefix_hits || !prefix_weighted || n <= 0 || stride <= 0) {
        return 0;
    }

    int hits = 0;
    long long weighted = 0;

    for (int i = 0; i < n; ++i) {
        int v = values[i * stride];

        if (v >= threshold) {
            hits += 1;
            weighted += (long long)v * (hits + (i & 1));
        } else if ((i % 3) == 1) {
            weighted -= v;
        }

        prefix_hits[i] = hits;
        prefix_weighted[i] = weighted;
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_prefix(const int *values, int n, int stride, int threshold, int *prefix_hits, long long *prefix_weighted)
{
    if (!values || !prefix_hits || !prefix_weighted || n <= 0 || stride <= 0) {
        return 0;
    }

    int hits = 0;
    long long weighted = 0;
    const ptrdiff_t elem_stride = (ptrdiff_t)stride;
    const ptrdiff_t byte_stride = elem_stride * (ptrdiff_t)sizeof(int);

    int i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const int32_t *base_in = (const int32_t *)(values + (ptrdiff_t)i * elem_stride);
        const vint32m1_t vv = __riscv_vlse32_v_i32m1(base_in, byte_stride, vl);

        const vbool32_t m_hit = __riscv_vmsge_vx_i32m1_b32(vv, threshold, vl);
        const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero32, 1, m_hit, vl);

        vint32m1_t vscan = vinc;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            const vint32m1_t vsh = __riscv_vslideup_vx_i32m1(vzero32, vscan, shift, vl);
            vscan = __riscv_vadd_vv_i32m1(vscan, vsh, vl);
        }

        const vint32m1_t vh0 = __riscv_vmv_v_x_i32m1(hits, vl);
        const vint32m1_t vhits = __riscv_vadd_vv_i32m1(vscan, vh0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prefix_hits + i), vhits, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        const vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        const vint32m1_t vparity = __riscv_vand_vx_i32m1(vidx, 1, vl);
        const vint32m1_t vfactor32 = __riscv_vadd_vv_i32m1(vhits, vparity, vl);
        const vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vv, vfactor32, vl);

        const vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vidx, 3, vl);
        const vbool32_t m_mod1 = __riscv_vmseq_vx_i32m1_b32(vrem3, 1, vl);
        const vbool32_t m_else = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_hit, vl), m_mod1, vl);

        const vint64m2_t vv64 = __riscv_vwadd_vx_i64m2(vv, 0, vl);
        const vint64m2_t vneg64 = __riscv_vrsub_vx_i64m2(vv64, 0, vl);

        const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        vint64m2_t vdelta = __riscv_vmerge_vvm_i64m2(vzero64, vneg64, m_else, vl);
        vdelta = __riscv_vmerge_vvm_i64m2(vdelta, vprod, m_hit, vl);

        vint64m2_t vscan64 = vdelta;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            const vint64m2_t vsh = __riscv_vslideup_vx_i64m2(vzero64, vscan64, shift, vl);
            vscan64 = __riscv_vadd_vv_i64m2(vscan64, vsh, vl);
        }

        const vint64m2_t vweighted = __riscv_vadd_vx_i64m2(vscan64, (int64_t)weighted, vl);
        __riscv_vse64_v_i64m2((int64_t *)(prefix_weighted + i), vweighted, vl);

        hits = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vhits, vl - 1, vl));
        weighted = (long long)__riscv_vmv_x_s_i64m2_i64(__riscv_vslidedown_vx_i64m2(vweighted, vl - 1, vl));

        i += (int)vl;
    }

    return hits;
}
