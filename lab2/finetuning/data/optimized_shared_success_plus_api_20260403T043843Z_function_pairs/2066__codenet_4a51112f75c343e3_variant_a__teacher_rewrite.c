/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2066
 * Dataset record id: teacher::codenet_4a51112f75c343e3_variant_a::grounded_direct_v1
 * sample_id: codenet_4a51112f75c343e3_variant_a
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
void compute_strided_conditional_prefix(const int *src, int n, int stride, long long mod,
                                        long long *weight, long long *recip, long long *prefix) {
    if (n <= 0 || stride <= 0 || mod <= 1) {
        return;
    }

    weight[0] = 1 % mod;
    recip[0] = 0;
    if (n > 1) {
        recip[1] = 1;
    }

    long long running = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        long long value = (long long)src[idx] % mod;
        if (value < 0) {
            value += mod;
        }

        if (i > 0) {
            weight[i] = (weight[i - 1] * (long long)(i + 1)) % mod;
        }
        if (i > 1) {
            int r = (int)(mod % i);
            recip[i] = (mod - ((mod / i) * recip[r]) % mod) % mod;
        }

        long long term = (value * weight[i]) % mod;
        if ((i & 1) != 0 && i > 1) {
            term = (term * recip[i]) % mod;
        }

        running += term;
        running %= mod;

        if (i > 0 && src[idx] < src[idx - stride]) {
            long long gap = ((long long)src[idx - stride] - (long long)src[idx]) % mod;
            running += gap;
            if (running >= mod) {
                running -= mod;
            }
        }

        prefix[i] = running;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_strided_conditional_prefix(const int *src, int n, int stride, long long mod, long long *weight, long long *recip, long long *prefix)
{
    if (n <= 0 || stride <= 0 || mod <= 1) {
        return;
    }

    weight[0] = 1 % mod;
    recip[0] = 0;
    if (n > 1) {
        recip[1] = 1;
    }

    for (int i = 1; i < n; ++i) {
        weight[i] = (weight[i - 1] * (long long)(i + 1)) % mod;
    }
    for (int i = 2; i < n; ++i) {
        int r = (int)(mod % i);
        recip[i] = (mod - ((mod / i) * recip[r]) % mod) % mod;
    }

    long long running = 0;
    {
        long long value = (long long)src[0] % mod;
        if (value < 0) {
            value += mod;
        }
        long long term = (value * weight[0]) % mod;
        running += term;
        running %= mod;
        prefix[0] = running;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int i = 1;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        __riscv_vsetvl_e32mf2(vl);
        const int32_t *curr_p = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        const int32_t *prev_p = (const int32_t *)(src + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride);
        vint32mf2_t vcurr32 = __riscv_vlse32_v_i32mf2(curr_p, byte_stride, vl);
        vint32mf2_t vprev32 = __riscv_vlse32_v_i32mf2(prev_p, byte_stride, vl);

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t vcurr = __riscv_vwcvt_x_x_v_i64m1(vcurr32, vl);
        vint64m1_t vprev = __riscv_vwcvt_x_x_v_i64m1(vprev32, vl);

        const int64_t *wptr = (const int64_t *)(weight + i);
        const int64_t *rptr = (const int64_t *)(recip + i);
        vint64m1_t vw = __riscv_vle64_v_i64m1(wptr, vl);
        vint64m1_t vr = __riscv_vle64_v_i64m1(rptr, vl);

        const int64_t mod_l = (int64_t)mod;
        vint64m1_t vval = __riscv_vrem_vx_i64m1(vcurr, mod_l, vl);
        vbool64_t mneg = __riscv_vmslt_vx_i64m1_b64(vval, 0, vl);
        vint64m1_t vval_plus = __riscv_vadd_vx_i64m1(vval, mod_l, vl);
        vval = __riscv_vmerge_vvm_i64m1(vval, vval_plus, mneg, vl);

        vint64m1_t vterm = __riscv_vmul_vv_i64m1(vval, vw, vl);
        vterm = __riscv_vrem_vx_i64m1(vterm, mod_l, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vpar = __riscv_vand_vx_u64m1(vid, 1, vl);
        if (i & 1) {
            vpar = __riscv_vxor_vx_u64m1(vpar, 1, vl);
        }
        vbool64_t modd = __riscv_vmsne_vx_u64m1_b64(vpar, 0, vl);
        vuint64m1_t vidx = __riscv_vadd_vx_u64m1(vid, (uint64_t)i, vl);
        vbool64_t mgt1 = __riscv_vmsgtu_vx_u64m1_b64(vidx, 1, vl);
        vbool64_t mmul = __riscv_vmand_mm_b64(modd, mgt1, vl);
        vint64m1_t vterm_mul = __riscv_vmul_vv_i64m1(vterm, vr, vl);
        vterm_mul = __riscv_vrem_vx_i64m1(vterm_mul, mod_l, vl);
        vterm = __riscv_vmerge_vvm_i64m1(vterm, vterm_mul, mmul, vl);

        vbool64_t mdec = __riscv_vmslt_vv_i64m1_b64(vcurr, vprev, vl);
        vint64m1_t vdiff = __riscv_vsub_vv_i64m1(vprev, vcurr, vl);
        vdiff = __riscv_vrem_vx_i64m1(vdiff, mod_l, vl);
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vgap = __riscv_vmerge_vvm_i64m1(vzero, vdiff, mdec, vl);

        vint64m1_t vdelta = __riscv_vadd_vv_i64m1(vterm, vgap, vl);
        vint64m1_t vdelta_minus = __riscv_vsub_vx_i64m1(vdelta, mod_l, vl);
        vbool64_t mdelta_ge = __riscv_vmsge_vx_i64m1_b64(vdelta, mod_l, vl);
        vdelta = __riscv_vmerge_vvm_i64m1(vdelta, vdelta_minus, mdelta_ge, vl);

        vint64m1_t vscan = vdelta;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint64m1_t vtmp = __riscv_vslideup_vx_i64m1(vzero, vscan, shift, vl);
            vint64m1_t vsum = __riscv_vadd_vv_i64m1(vscan, vtmp, vl);
            vint64m1_t vsum_minus = __riscv_vsub_vx_i64m1(vsum, mod_l, vl);
            vbool64_t mge = __riscv_vmsge_vx_i64m1_b64(vsum, mod_l, vl);
            vscan = __riscv_vmerge_vvm_i64m1(vsum, vsum_minus, mge, vl);
        }

        vint64m1_t vprefix = __riscv_vadd_vx_i64m1(vscan, (int64_t)running, vl);
        vint64m1_t vprefix_minus = __riscv_vsub_vx_i64m1(vprefix, mod_l, vl);
        vbool64_t mprefix_ge = __riscv_vmsge_vx_i64m1_b64(vprefix, mod_l, vl);
        vprefix = __riscv_vmerge_vvm_i64m1(vprefix, vprefix_minus, mprefix_ge, vl);

        __riscv_vse64_v_i64m1((int64_t *)(prefix + i), vprefix, vl);

        vint64m1_t vlast = __riscv_vslidedown_vx_i64m1(vprefix, (size_t)(vl - 1), vl);
        running = (long long)__riscv_vmv_x_s_i64m1_i64(vlast);

        i += (int)vl;
    }
}
