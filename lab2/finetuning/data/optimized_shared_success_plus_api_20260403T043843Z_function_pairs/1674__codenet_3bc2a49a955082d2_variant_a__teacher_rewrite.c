/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1674
 * Dataset record id: teacher::codenet_3bc2a49a955082d2_variant_a::grounded_direct_v1
 * sample_id: codenet_3bc2a49a955082d2_variant_a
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
long long build_strided_fenwick_score(const int *src, int n, int stride, long long base, long long *tree) {
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    int i = 0;
    while (i <= n) {
        tree[i] = 0;
        i++;
    }

    i = 0;
    while (i < n) {
        long long v = (long long)src[i * stride];
        long long delta = v + base;

        if ((v < 0 && (i & 1) == 0) || (v > 0 && (i & 1) != 0)) {
            delta = base - v;
        }

        int idx = i + 1;
        while (idx <= n) {
            tree[idx] += delta;
            idx += (idx & -idx);
        }
        i++;
    }

    long long score = 0;
    i = 1;
    while (i <= n) {
        long long prefix = 0;
        int idx = i;
        while (idx > 0) {
            prefix += tree[idx];
            idx -= (idx & -idx);
        }

        if ((i % stride) == 0) {
            if (prefix >= 0) {
                score += prefix;
            } else {
                score -= prefix;
            }
        } else if (prefix > base) {
            score += (prefix - base);
        }

        i++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_strided_fenwick_score(const int *src, int n, int stride, long long base, long long *tree)
{
    if (n <= 0 || stride <= 0) {
        return 0;
    }

    tree[0] = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vint64m1_t vscore_acc = __riscv_vmv_v_x_i64m1(0, vlmax);

    long long carry = 0;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        __riscv_vsetvl_e32mf2(vl);
        const int32_t *sp = (const int32_t *)(src + (ptrdiff_t)i * (ptrdiff_t)stride);
        vint32mf2_t vsrc = __riscv_vlse32_v_i32mf2(sp, byte_stride, vl);

        __riscv_vsetvl_e64m1(vl);
        vint64m1_t vval = __riscv_vwcvt_x_x_v_i64m1(vsrc, vl);
        vbool64_t mneg_val = __riscv_vmslt_vx_i64m1_b64(vval, 0, vl);
        vint64m1_t vabs = __riscv_vmerge_vvm_i64m1(vval, __riscv_vneg_v_i64m1(vval, vl), mneg_val, vl);

        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vuint64m1_t vpar = __riscv_vand_vx_u64m1(vid, 1, vl);
        if (i & 1) {
            vpar = __riscv_vxor_vx_u64m1(vpar, 1, vl);
        }

        vbool64_t modd = __riscv_vmsne_vx_u64m1_b64(vpar, 0, vl);
        vint64m1_t vneg = __riscv_vneg_v_i64m1(vabs, vl);
        vint64m1_t vsigned = __riscv_vmerge_vvm_i64m1(vabs, vneg, modd, vl);

        vint64m1_t vdelta = __riscv_vadd_vx_i64m1(vsigned, (int64_t)base, vl);
        __riscv_vse64_v_i64m1((int64_t *)(tree + (ptrdiff_t)i + 1), vdelta, vl);

        vint64m1_t vscan = vdelta;
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint64m1_t vtmp = __riscv_vslideup_vx_i64m1(vzero, vscan, shift, vl);
            vscan = __riscv_vadd_vv_i64m1(vscan, vtmp, vl);
        }

        vint64m1_t vprefix = __riscv_vadd_vx_i64m1(vscan, carry, vl);

        vbool64_t mneg_prefix = __riscv_vmslt_vx_i64m1_b64(vprefix, 0, vl);
        vint64m1_t vabs_prefix =
            __riscv_vmerge_vvm_i64m1(vprefix, __riscv_vneg_v_i64m1(vprefix, vl), mneg_prefix, vl);
        vint64m1_t vminus_base = __riscv_vsub_vx_i64m1(vprefix, (int64_t)base, vl);
        vbool64_t mgt_base = __riscv_vmsgt_vx_i64m1_b64(vprefix, (int64_t)base, vl);
        vint64m1_t vcontrib = __riscv_vmerge_vvm_i64m1(vzero, vminus_base, mgt_base, vl);

        vuint64m1_t vpos = __riscv_vadd_vx_u64m1(vid, (uint64_t)(i + 1), vl);
        vuint64m1_t vrem = __riscv_vremu_vx_u64m1(vpos, (uint64_t)stride, vl);
        vbool64_t mdiv = __riscv_vmseq_vx_u64m1_b64(vrem, 0, vl);
        vcontrib = __riscv_vmerge_vvm_i64m1(vcontrib, vabs_prefix, mdiv, vl);

        vscore_acc = __riscv_vadd_vv_i64m1(vscore_acc, vcontrib, vl);

        vint64m1_t vlast = __riscv_vslidedown_vx_i64m1(vprefix, (size_t)(vl - 1), vl);
        carry = (long long)__riscv_vmv_x_s_i64m1_i64(vlast);

        i += (int)vl;
    }

    __riscv_vsetvl_e64m1(vlmax);
    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vscore_acc, vinit, vlmax);
    long long score = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

    for (int idx = 1; idx <= n; ++idx) {
        int parent = idx + (idx & -idx);
        if (parent <= n) {
            tree[parent] += tree[idx];
        }
    }

    return score;
}
