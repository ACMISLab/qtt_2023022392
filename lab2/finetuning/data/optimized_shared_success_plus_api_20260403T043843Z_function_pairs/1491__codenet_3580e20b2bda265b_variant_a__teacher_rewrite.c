/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1491
 * Dataset record id: teacher::codenet_3580e20b2bda265b_variant_a::grounded_direct_v1
 * sample_id: codenet_3580e20b2bda265b_variant_a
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
int prime_stride_conditional_reduce(const int *input, int n, int *out, int out_len)
{
    const int strides[] = {2, 3, 5, 7, 11, 13, 17, 19};
    const int stride_count = (int)(sizeof(strides) / sizeof(strides[0]));
    int used, s;
    long long total = 0;

    if (input == 0 || out == 0 || n <= 0 || out_len <= 0) {
        return 0;
    }

    used = out_len < stride_count ? out_len : stride_count;

    for (s = 0; s < used; ++s) {
        int step = strides[s];
        int start = (s % step) % n;
        int idx;
        int last = input[start];
        long long acc = 0;

        for (idx = start; idx < n; idx += step) {
            int v = *(input + idx);
            long long delta = (long long)v - (long long)last;

            if (delta >= 0) {
                acc += delta;
            } else {
                acc += (-delta) / 2;
            }

            if ((idx / step) & 1) {
                if (v > step) {
                    acc += step;
                } else if (v < -step) {
                    acc -= step;
                }
            } else if ((v & 1) == 0) {
                acc -= 1;
            }

            last = v;
        }

        if (acc > 2147483647LL) {
            out[s] = 2147483647;
        } else if (acc < (-2147483647LL - 1)) {
            out[s] = -2147483647 - 1;
        } else {
            out[s] = (int)acc;
        }

        total += out[s] >= 0 ? out[s] : -(long long)out[s];
    }

    for (s = used; s < out_len; ++s) {
        out[s] = 0;
    }

    if (total > 2147483647LL) {
        return 2147483647;
    }
    return (int)total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_stride_conditional_reduce(const int *input, int n, int *out, int out_len)
{
    const int strides[] = {2, 3, 5, 7, 11, 13, 17, 19};
    const int stride_count = (int)(sizeof(strides) / sizeof(strides[0]));
    int used, s;
    long long total = 0;

    if (input == 0 || out == 0 || n <= 0 || out_len <= 0) {
        return 0;
    }

    used = out_len < stride_count ? out_len : stride_count;

    for (s = 0; s < used; ++s) {
        int step = strides[s];
        int start = (s % step) % n;
        int idx = start;
        int last = input[start];
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        int k_base = 0;

        while (idx < n) {
            int remain = n - idx;
            size_t avl = (size_t)((remain + step - 1) / step);
            size_t vl = __riscv_vsetvl_e32m1(avl);

            ptrdiff_t bstride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(input + idx), bstride, vl);
            vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(v, last, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vint64m2_t vprev64 = __riscv_vsext_vf2_i64m2(vprev, vl);
            vint64m2_t vdelta = __riscv_vsub_vv_i64m2(v64, vprev64, vl);

            vint64m2_t vpos = __riscv_vmax_vx_i64m2(vdelta, 0, vl);
            vint64m2_t vneg = __riscv_vneg_v_i64m2(__riscv_vmin_vx_i64m2(vdelta, 0, vl), vl);
            vint64m2_t vcontrib = __riscv_vadd_vv_i64m2(vpos, __riscv_vsra_vx_i64m2(vneg, 1, vl), vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)k_base, vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vpar, 0, vl);
            vbool32_t mevenlane = __riscv_vmnot_m_b32(modd, vl);

            vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(v, step, vl);
            vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(v, -step, vl);
            vbool32_t madd = __riscv_vmand_mm_b32(modd, mgt, vl);
            vbool32_t msub = __riscv_vmand_mm_b32(modd, mlt, vl);

            vint32m1_t vand1 = __riscv_vand_vx_i32m1(v, 1, vl);
            vbool32_t mveven = __riscv_vmseq_vx_i32m1_b32(vand1, 0, vl);
            vbool32_t msub1 = __riscv_vmand_mm_b32(mevenlane, mveven, vl);

            vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0LL, vl);
            vcontrib = __riscv_vadd_vv_i64m2(
                vcontrib, __riscv_vmerge_vxm_i64m2(vzero64, (long long)step, madd, vl),
                vl);
            vcontrib = __riscv_vadd_vv_i64m2(
                vcontrib, __riscv_vmerge_vxm_i64m2(vzero64, -(long long)step, msub, vl),
                vl);
            vcontrib = __riscv_vadd_vv_i64m2(
                vcontrib, __riscv_vmerge_vxm_i64m2(vzero64, -1LL, msub1, vl), vl);

            vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vl);

            vint32m1_t vlast_vec = __riscv_vslidedown_vx_i32m1(v, (long)(vl - 1), vl);
            last = (int)__riscv_vmv_x_s_i32m1_i32(vlast_vec);

            idx += (int)vl * step;
            k_base += (int)vl;
        }

        vint64m1_t vred_init = __riscv_vmv_v_x_i64m1(0, vlmax);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vred_init, vlmax);
        long long acc = __riscv_vmv_x_s_i64m1_i64(vred);

        if (acc > 2147483647LL) {
            out[s] = 2147483647;
        } else if (acc < (-2147483647LL - 1)) {
            out[s] = -2147483647 - 1;
        } else {
            out[s] = (int)acc;
        }

        total += out[s] >= 0 ? out[s] : -(long long)out[s];
    }

    for (s = used; s < out_len; ++s) {
        out[s] = 0;
    }

    if (total > 2147483647LL) {
        return 2147483647;
    }
    return (int)total;
}
