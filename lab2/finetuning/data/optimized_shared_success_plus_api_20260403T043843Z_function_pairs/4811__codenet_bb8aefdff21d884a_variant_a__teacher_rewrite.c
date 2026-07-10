/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4811
 * Dataset record id: teacher::codenet_bb8aefdff21d884a_variant_a::grounded_direct_v1
 * sample_id: codenet_bb8aefdff21d884a_variant_a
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
int strided_common_factor_reduce(const int *x, const int *y, int n, int stride, int cutoff, int *out)
{
    int total = 0;
    if (n <= 0 || stride <= 0 || x == 0 || y == 0 || out == 0) {
        return 0;
    }

    if (cutoff < 1) {
        cutoff = 1;
    }

    for (int i = 0; i < n; i += stride) {
        int a = x[i];
        int b = y[i];
        if (a < 0) a = -a;
        if (b < 0) b = -b;

        int limit = (a < b) ? a : b;
        int best = 1;

        for (int d = limit; d > 0; --d) {
            if ((a % d == 0) && (b % d == 0)) {
                best = d;
                break;
            }
        }

        if (best >= cutoff) {
            out[i] = best;
        } else if (i >= stride && out[i - stride] > 0) {
            out[i] = out[i - stride] - 1;
            if (out[i] < 0) {
                out[i] = 0;
            }
        } else {
            out[i] = 0;
        }

        total += out[i];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_common_factor_reduce(const int *x, const int *y, int n, int stride, int cutoff, int *out)
{
    if (n <= 0 || stride <= 0 || x == 0 || y == 0 || out == 0) {
        return 0;
    }

    if (cutoff < 1) {
        cutoff = 1;
    }

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vtotal = vzero;

    int prev_out_value = 0;
    int k = 0;

    while (k + (int)vl <= count) {
        const int *xbase = x + k * stride;
        const int *ybase = y + k * stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)xbase, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1((const int32_t *)ybase, byte_stride, vl);

        vint32m1_t sx = __riscv_vsra_vx_i32m1(vx, 31, vl);
        vx = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vx, sx, vl), sx, vl);
        vint32m1_t sy = __riscv_vsra_vx_i32m1(vy, 31, vl);
        vy = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vy, sy, vl), sy, vl);

        vbool32_t x0 = __riscv_vmseq_vx_i32m1_b32(vx, 0, vl);
        vbool32_t y0 = __riscv_vmseq_vx_i32m1_b32(vy, 0, vl);
        vbool32_t any0 = __riscv_vmor_mm_b32(x0, y0, vl);

        vint32m1_t va = vx;
        vint32m1_t vb = vy;
        for (;;) {
            vbool32_t active = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
            if (__riscv_vcpop_m_b32(active, vl) == 0) {
                break;
            }

            vbool32_t vb0 = __riscv_vmseq_vx_i32m1_b32(vb, 0, vl);
            vint32m1_t vb_safe = __riscv_vmerge_vxm_i32m1(vb, 1, vb0, vl);
            vint32m1_t rem = __riscv_vrem_vv_i32m1(va, vb_safe, vl);

            va = __riscv_vmerge_vvm_i32m1(va, vb, active, vl);
            vb = __riscv_vmerge_vvm_i32m1(vb, rem, active, vl);
        }

        vint32m1_t vbest = __riscv_vmerge_vxm_i32m1(va, 1, any0, vl);
        vbool32_t vsmall = __riscv_vmslt_vx_i32m1_b32(vbest, cutoff, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vid1_u = __riscv_vadd_vx_u32m1(vid, 1, vl);
        vint32m1_t vid1 = __riscv_vreinterpret_v_u32m1_i32m1(vid1_u);

        vint32m1_t vpos = __riscv_vmerge_vxm_i32m1(vid1, 0, vsmall, vl);
        vint32m1_t vbase = __riscv_vmerge_vxm_i32m1(vbest, prev_out_value, vsmall, vl);

        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t pos_shift = __riscv_vslideup_vx_i32m1(vzero, vpos, shift, vl);
            vint32m1_t base_shift = __riscv_vslideup_vx_i32m1(vbase, vbase, shift, vl);
            vbool32_t take = __riscv_vmslt_vv_i32m1_b32(vpos, pos_shift, vl);
            vpos = __riscv_vmerge_vvm_i32m1(vpos, pos_shift, take, vl);
            vbase = __riscv_vmerge_vvm_i32m1(vbase, base_shift, take, vl);
        }

        vint32m1_t vdist = __riscv_vsub_vv_i32m1(vid1, vpos, vl);
        vint32m1_t vout = __riscv_vsub_vv_i32m1(vbase, vdist, vl);
        vout = __riscv_vmax_vx_i32m1(vout, 0, vl);

        __riscv_vsse32_v_i32m1((int32_t *)(out + k * stride), byte_stride, vout, vl);
        vtotal = __riscv_vadd_vv_i32m1(vtotal, vout, vl);
        prev_out_value = out[(k + (int)vl - 1) * stride];
        k += (int)vl;
    }

    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vl);
    int32_t total = 0;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_i32m1(&total, vsum, vl1);

    for (int i = k * stride; i < n; i += stride) {
        int a = x[i];
        int b = y[i];
        if (a < 0)
            a = -a;
        if (b < 0)
            b = -b;

        int best = 1;
        if (a != 0 && b != 0) {
            int aa = a;
            int bb = b;
            while (bb != 0) {
                int t = aa % bb;
                aa = bb;
                bb = t;
            }
            best = aa;
        }

        int value;
        if (best >= cutoff) {
            value = best;
        } else if (i >= stride && prev_out_value > 0) {
            value = prev_out_value - 1;
        } else {
            value = 0;
        }

        out[i] = value;
        total += value;
        prev_out_value = value;
    }

    return total;
}
