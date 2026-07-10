/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3946
 * Dataset record id: teacher::codenet_96caaf003edd70e6_variant_a::grounded_direct_v1
 * sample_id: codenet_96caaf003edd70e6_variant_a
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
int reduce_stride_disorder(const int *x, const int *y, int n, int stride, long long *score) {
    if (!x || !y || !score || n <= 0 || stride <= 0) {
        return -1;
    }

    long long acc = 0;
    int x_non_decreasing = 1;
    int y_non_decreasing = 1;

    for (int j = 1; j < n; ++j) {
        int cur = x[j * stride];
        int prev = x[(j - 1) * stride];
        if (cur < prev) {
            x_non_decreasing = 0;
            acc += (long long)(prev - cur) * (j + 1);
        } else {
            acc += (long long)(cur - prev);
        }
    }

    for (int i = 1; i < n; ++i) {
        int cur = y[i * stride];
        int prev = y[(i - 1) * stride];
        if (cur < prev) {
            y_non_decreasing = 0;
            acc += (long long)(prev - cur) * (i + 3);
        } else if ((i & 1) == 0) {
            acc -= (long long)(cur - prev);
        } else {
            acc += (long long)(cur - prev);
        }
    }

    for (int k = 0; k < n; ++k) {
        int xv = x[k * stride];
        int yv = y[k * stride];
        if (xv > yv) {
            acc += (long long)(xv - yv);
        } else {
            acc -= (long long)(yv - xv) / 2;
        }
    }

    *score = acc;
    return x_non_decreasing && y_non_decreasing;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_disorder(const int *x, const int *y, int n, int stride, long long *score)
{
    if (!x || !y || !score || n <= 0 || stride <= 0) {
        return -1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    long long acc = 0;
    int x_non_decreasing = 1;
    int y_non_decreasing = 1;

    int x_limit = n - 1;
    if (x_limit > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)x_limit);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vbool32_t vbad = __riscv_vmsne_vx_i32m1_b32(__riscv_vmv_v_x_i32m1(0, vl), 0, vl);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        int base = 1;
        int full = x_limit / (int)vl;
        for (int it = 0; it < full; ++it) {
            vint32m1_t vcur =
                __riscv_vlse32_v_i32m1((const int32_t *)(x + (ptrdiff_t)base * stride), byte_stride, vl);
            vint32m1_t vprev =
                __riscv_vlse32_v_i32m1((const int32_t *)(x + (ptrdiff_t)(base - 1) * stride), byte_stride, vl);

            vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
            vbad = __riscv_vmor_mm_b32(vbad, mlt, vl);
            vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vint32m1_t vdiff_neg = __riscv_vsub_vv_i32m1(vprev, vcur, vl);
            vuint32m1_t vweight_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(base + 1), vl);
            vint32m1_t vweight = __riscv_vreinterpret_v_u32m1_i32m1(vweight_u);

            vacc = __riscv_vwmacc_vv_i64m2_m(mge, vacc, vdiff, vone, vl);
            vacc = __riscv_vwmacc_vv_i64m2_m(mlt, vacc, vdiff_neg, vweight, vl);

            base += (int)vl;
        }

        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vl);
        acc += __riscv_vmv_x_s_i64m1_i64(vsum);

        if (__riscv_vcpop_m_b32(vbad, vl) != 0) {
            x_non_decreasing = 0;
        }

        for (int j = base; j < n; ++j) {
            int cur = x[j * stride];
            int prev = x[(j - 1) * stride];
            if (cur < prev) {
                x_non_decreasing = 0;
                acc += (long long)(prev - cur) * (long long)(j + 1);
            } else {
                acc += (long long)(cur - prev);
            }
        }
    }

    int y_limit = n - 1;
    if (y_limit > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)y_limit);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vbool32_t vbad = __riscv_vmsne_vx_i32m1_b32(__riscv_vmv_v_x_i32m1(0, vl), 0, vl);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        int base = 1;
        int full = y_limit / (int)vl;
        for (int it = 0; it < full; ++it) {
            vint32m1_t vcur =
                __riscv_vlse32_v_i32m1((const int32_t *)(y + (ptrdiff_t)base * stride), byte_stride, vl);
            vint32m1_t vprev =
                __riscv_vlse32_v_i32m1((const int32_t *)(y + (ptrdiff_t)(base - 1) * stride), byte_stride, vl);

            vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
            vbad = __riscv_vmor_mm_b32(vbad, mlt, vl);
            vbool32_t mge = __riscv_vmnot_m_b32(mlt, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vl);
            vint32m1_t vdiff_neg = __riscv_vsub_vv_i32m1(vprev, vcur, vl);
            vuint32m1_t vweight_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)(base + 3), vl);
            vint32m1_t vweight = __riscv_vreinterpret_v_u32m1_i32m1(vweight_u);

            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);
            vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vidx, 1u, vl);
            vuint32m1_t vsign_u = __riscv_vsll_vx_u32m1(vlsb, 1, vl);
            vsign_u = __riscv_vsub_vx_u32m1(vsign_u, 1u, vl);
            vint32m1_t vsign = __riscv_vreinterpret_v_u32m1_i32m1(vsign_u);

            vacc = __riscv_vwmacc_vv_i64m2_m(mlt, vacc, vdiff_neg, vweight, vl);
            vacc = __riscv_vwmacc_vv_i64m2_m(mge, vacc, vdiff, vsign, vl);

            base += (int)vl;
        }

        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vl);
        acc += __riscv_vmv_x_s_i64m1_i64(vsum);

        if (__riscv_vcpop_m_b32(vbad, vl) != 0) {
            y_non_decreasing = 0;
        }

        for (int i = base; i < n; ++i) {
            int cur = y[i * stride];
            int prev = y[(i - 1) * stride];
            if (cur < prev) {
                y_non_decreasing = 0;
                acc += (long long)(prev - cur) * (long long)(i + 3);
            } else if ((i & 1) == 0) {
                acc -= (long long)(cur - prev);
            } else {
                acc += (long long)(cur - prev);
            }
        }
    }

    if (n > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)n);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vnegone = __riscv_vmv_v_x_i32m1(-1, vl);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        int base = 0;
        int full = n / (int)vl;
        for (int it = 0; it < full; ++it) {
            vint32m1_t vx =
                __riscv_vlse32_v_i32m1((const int32_t *)(x + (ptrdiff_t)base * stride), byte_stride, vl);
            vint32m1_t vy =
                __riscv_vlse32_v_i32m1((const int32_t *)(y + (ptrdiff_t)base * stride), byte_stride, vl);

            vbool32_t mgt = __riscv_vmsgt_vv_i32m1_b32(vx, vy, vl);
            vbool32_t mle = __riscv_vmnot_m_b32(mgt, vl);

            vint32m1_t vdiff_xy = __riscv_vsub_vv_i32m1(vx, vy, vl);
            vint32m1_t vdiff_yx = __riscv_vsub_vv_i32m1(vy, vx, vl);
            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff_yx, 1, vl);

            vacc = __riscv_vwmacc_vv_i64m2_m(mgt, vacc, vdiff_xy, vone, vl);
            vacc = __riscv_vwmacc_vv_i64m2_m(mle, vacc, vhalf, vnegone, vl);

            base += (int)vl;
        }

        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vl);
        acc += __riscv_vmv_x_s_i64m1_i64(vsum);

        for (int k = base; k < n; ++k) {
            int xv = x[k * stride];
            int yv = y[k * stride];
            if (xv > yv) {
                acc += (long long)(xv - yv);
            } else {
                acc -= (long long)(yv - xv) / 2;
            }
        }
    }

    *score = acc;
    return x_non_decreasing && y_non_decreasing;
}
