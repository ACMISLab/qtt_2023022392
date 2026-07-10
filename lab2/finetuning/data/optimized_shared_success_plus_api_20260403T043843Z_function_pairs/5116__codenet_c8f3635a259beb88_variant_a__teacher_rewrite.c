/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5116
 * Dataset record id: teacher::codenet_c8f3635a259beb88_variant_a::grounded_direct_v1
 * sample_id: codenet_c8f3635a259beb88_variant_a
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
long long strided_kmp_reduce(const int *data, int n, int stride,
                             const int *pattern, int m,
                             int *kmp_next, int *match_count) {
    if (match_count) {
        *match_count = 0;
    }
    if (!data || !pattern || !kmp_next || n <= 0 || m <= 0 || stride <= 0) {
        return 0;
    }

    kmp_next[0] = -1;
    int suffix = 0;
    int prefix = -1;
    while (suffix < m) {
        while (prefix >= 0 && pattern[suffix] != pattern[prefix]) {
            prefix = kmp_next[prefix];
        }
        ++suffix;
        ++prefix;
        kmp_next[suffix] = prefix;
    }

    long long acc = 0;
    int matched = 0;
    int state = 0;
    int idx = 0;

    while (idx < n) {
        int v = data[idx];

        while (state >= 0 && (state == m || v != pattern[state])) {
            state = kmp_next[state];
        }
        ++state;

        if (state == m) {
            ++matched;
            acc += (long long)v * (idx + matched);
            state = kmp_next[state];
        } else {
            int diff = v - pattern[state];
            if (diff >= 0) {
                acc += diff;
            } else {
                acc -= diff;
            }
        }

        idx += stride;
    }

    if (match_count) {
        *match_count = matched;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_kmp_reduce(const int *data, int n, int stride, const int *pattern, int m, int *kmp_next, int *match_count)
{
    if (match_count) {
        *match_count = 0;
    }
    if (!data || !pattern || !kmp_next || n <= 0 || m <= 0 || stride <= 0) {
        return 0;
    }

    kmp_next[0] = -1;
    int suffix = 0;
    int prefix = -1;
    while (suffix < m) {
        while (prefix >= 0 && pattern[suffix] != pattern[prefix]) {
            prefix = kmp_next[prefix];
        }
        ++suffix;
        ++prefix;
        kmp_next[suffix] = prefix;
    }

    int matched = 0;
    int state = 0;
    int idx = 0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint64m2_t vacc64 = __riscv_vmv_v_x_i64m2(0, vlmax);

    int vbuf[vlmax];
    int statebuf[vlmax];
    int factorbuf[vlmax];
    uint32_t matchbuf[vlmax];

    while (idx < n) {
        int rem = n - idx;
        size_t remaining = (size_t)((rem + stride - 1) / stride);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        int cur_idx = idx;
        for (size_t lane = 0; lane < vl; ++lane) {
            int v = data[cur_idx];

            while (state >= 0 && (state == m || v != pattern[state])) {
                state = kmp_next[state];
            }
            ++state;

            vbuf[lane] = v;
            if (state == m) {
                ++matched;
                matchbuf[lane] = 1u;
                factorbuf[lane] = cur_idx + matched;
                statebuf[lane] = 0;
                state = kmp_next[state];
            } else {
                matchbuf[lane] = 0u;
                factorbuf[lane] = 0;
                statebuf[lane] = state;
            }

            cur_idx += stride;
        }

        vint32m1_t vv = __riscv_vle32_v_i32m1(vbuf, vl);
        vint32m1_t vfactor = __riscv_vle32_v_i32m1(factorbuf, vl);
        vuint32m1_t vmatch_u = __riscv_vle32_v_u32m1(matchbuf, vl);
        vuint32m1_t vstate_u = __riscv_vle32_v_u32m1((const uint32_t *)statebuf, vl);

        vint64m2_t vv64 = __riscv_vsext_vf2_i64m2(vv, vl);
        vint64m2_t vfac64 = __riscv_vsext_vf2_i64m2(vfactor, vl);
        vint64m2_t vmatch64 = __riscv_vmul_vv_i64m2(vv64, vfac64, vl);

        vuint32m1_t voff = __riscv_vmul_vx_u32m1(vstate_u, 4u, vl);
        vint32m1_t vpat = __riscv_vluxei32_v_i32m1((const int32_t *)pattern, voff, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vv, vpat, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdiff, 0, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vl);
        vint64m2_t vabs64 = __riscv_vsext_vf2_i64m2(vabs, vl);

        vbool32_t m_is_match = __riscv_vmsne_vx_u32m1_b32(vmatch_u, 0u, vl);
        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vabs64, vmatch64, m_is_match, vl);
        vacc64 = __riscv_vadd_vv_i64m2_tu(vacc64, vacc64, vcontrib, vl);

        idx = cur_idx;
    }

    if (match_count) {
        *match_count = matched;
    }

    const vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc64, vinit, vlmax);
    return __riscv_vmv_x_s_i64m1_i64(vred);
}
