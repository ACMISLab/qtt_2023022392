/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4652
 * Dataset record id: teacher::codenet_b418d8dcf49b8853_variant_a::grounded_direct_v1
 * sample_id: codenet_b418d8dcf49b8853_variant_a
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
long long reduce_strided_conditional(const int *a, const int *b, int n, int stride, int gate, int *trace) {
    if (a == 0 || b == 0 || trace == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long weighted_sum = 0;
    long long spill = 0;
    long long running = 0;

    for (int i = 0, idx = 0; i < n; ++i, idx += stride) {
        long long prod = (long long)a[idx] * (long long)b[idx];
        if (prod > (long long)gate) {
            long long delta = prod - (long long)gate;
            running += delta;
            weighted_sum += delta * (long long)(i + 1);
        } else {
            long long deficit = (long long)gate - prod;
            spill += deficit;
            running -= deficit;
            if (running < 0) {
                running = 0;
            }
        }

        if (running > 2147483647LL) {
            trace[i] = 2147483647;
        } else {
            trace[i] = (int)running;
        }
    }

    return weighted_sum - spill;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_conditional(const int *a, const int *b, int n, int stride, int gate, int *trace)
{
    if (a == 0 || b == 0 || trace == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vspill = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vweighted = __riscv_vmv_v_x_i64m2(0, vlmax);

    int64_t base_sum = 0;
    int64_t min_prefix = 0;

    int i = 0;
    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int *ap = a + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *bp = b + (ptrdiff_t)i * (ptrdiff_t)stride;

        const vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)ap, byte_stride, vl);
        const vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)bp, byte_stride, vl);

        const vint64m2_t vprod = __riscv_vwmul_vv_i64m2(va, vb, vl);
        const vint64m2_t vx = __riscv_vsub_vx_i64m2(vprod, (int64_t)gate, vl);

        const vbool32_t m_pos = __riscv_vmsgt_vx_i64m2_b32(vx, 0LL, vl);
        const vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(vx, 0LL, vl);

        const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
        const vint64m2_t vpos = __riscv_vmerge_vvm_i64m2(vzero64, vx, m_pos, vl);

        const vuint32m1_t vpos32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        const vint32m1_t vpos32s = __riscv_vreinterpret_v_u32m1_i32m1(vpos32);
        vint64m2_t vwt = __riscv_vwadd_vx_i64m2(vpos32s, 0, vl);
        vwt = __riscv_vadd_vx_i64m2(vwt, 1LL, vl);

        const vint64m2_t vprod_w = __riscv_vmul_vv_i64m2(vpos, vwt, vl);
        vweighted = __riscv_vadd_vv_i64m2(vweighted, vprod_w, vl);

        const vint64m2_t vnegx = __riscv_vneg_v_i64m2(vx, vl);
        const vint64m2_t vdef = __riscv_vmerge_vvm_i64m2(vzero64, vnegx, m_neg, vl);
        vspill = __riscv_vadd_vv_i64m2(vspill, vdef, vl);

        vint64m2_t vpref = vx;
        for (size_t off = 1; off < vl; off <<= 1) {
            const vint64m2_t vshift = __riscv_vslideup_vx_i64m2(vzero64, vpref, off, vl);
            vpref = __riscv_vadd_vv_i64m2(vpref, vshift, vl);
        }

        const vint64m2_t vu = __riscv_vadd_vx_i64m2(vpref, base_sum, vl);

        vint64m2_t vminpref = vu;
        for (size_t off = 1; off < vl; off <<= 1) {
            const vint64m2_t vfill = __riscv_vmv_v_x_i64m2(0x7fffffffffffffffLL, vl);
            const vint64m2_t vshift = __riscv_vslideup_vx_i64m2(vfill, vminpref, off, vl);
            vminpref = __riscv_vmin_vv_i64m2(vminpref, vshift, vl);
        }

        const vint64m2_t vmin_prev = __riscv_vmv_v_x_i64m2(min_prefix, vl);
        const vint64m2_t vglob_min = __riscv_vmin_vv_i64m2(vminpref, vmin_prev, vl);
        const vint64m2_t vrunning = __riscv_vsub_vv_i64m2(vu, vglob_min, vl);

        const vint64m2_t vclamp = __riscv_vmin_vx_i64m2(vrunning, 2147483647LL, vl);
        const vint32m1_t vtrace = __riscv_vncvt_x_x_w_i32m1(vclamp, vl);
        __riscv_vse32_v_i32m1((int32_t *)(trace + i), vtrace, vl);

        const vint64m2_t vlast_u = __riscv_vslidedown_vx_i64m2(vu, (long)(vl - 1), vl);
        base_sum = __riscv_vmv_x_s_i64m2_i64(vlast_u);

        const vint64m2_t vlast_min = __riscv_vslidedown_vx_i64m2(vminpref, (long)(vl - 1), vl);
        const int64_t block_min = __riscv_vmv_x_s_i64m2_i64(vlast_min);
        if (block_min < min_prefix) {
            min_prefix = block_min;
        }

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    const vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t wsum = __riscv_vredsum_vs_i64m2_i64m1(vweighted, vzero, vlmax);
    const vint64m1_t ssum = __riscv_vredsum_vs_i64m2_i64m1(vspill, vzero, vlmax);

    const long long weighted_sum = __riscv_vmv_x_s_i64m1_i64(wsum);
    const long long spill = __riscv_vmv_x_s_i64m1_i64(ssum);
    return weighted_sum - spill;
}
