/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5834
 * Dataset record id: teacher::codenet_f498e502cd974162_variant_a::grounded_direct_v1
 * sample_id: codenet_f498e502cd974162_variant_a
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
int smooth_clip_reduce(const int *src, int *dst, int n, int stride, int clip)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || clip < 0) {
        return 0;
    }

    int sum = 0;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int s = src[idx];
        int d = dst[idx];

        if (s > clip) {
            d += s - clip;
        } else if (s < -clip) {
            d -= (-clip - s);
        } else {
            d = (3 * d + s) / 4;
        }

        dst[idx] = d;
        sum += d;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_clip_reduce(const int *src, int *dst, int n, int stride, int clip)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0 || clip < 0) {
        return 0;
    }

    const int low = -clip;

    size_t vl_max = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_max);

    if (stride == 1) {
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

            vint32m1_t vs =
                __riscv_vle32_v_i32m1((const int32_t *)src + i, vl);
            vint32m1_t vd =
                __riscv_vle32_v_i32m1((const int32_t *)dst + i, vl);

            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vs, clip, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vs, low, vl);

            vint32m1_t vdps = __riscv_vadd_vv_i32m1(vd, vs, vl);
            vint32m1_t d_hi = __riscv_vsub_vx_i32m1(vdps, clip, vl);
            vint32m1_t d_lo = __riscv_vadd_vx_i32m1(vdps, clip, vl);

            vint32m1_t two_d = __riscv_vsll_vx_i32m1(vd, 1, vl);
            vint32m1_t three_d = __riscv_vadd_vv_i32m1(two_d, vd, vl);
            vint32m1_t t = __riscv_vadd_vv_i32m1(three_d, vs, vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(t, 31, vl);
            vint32m1_t bias = __riscv_vand_vx_i32m1(sign, 3, vl);
            vint32m1_t t_adj = __riscv_vadd_vv_i32m1(t, bias, vl);
            vint32m1_t d_mid = __riscv_vsra_vx_i32m1(t_adj, 2, vl);

            vint32m1_t vout = d_mid;
            vout = __riscv_vmerge_vvm_i32m1(vout, d_hi, m_hi, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, d_lo, m_lo, vl);

            __riscv_vse32_v_i32m1((int32_t *)dst + i, vout, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);
            i += (int)vl;
        }
    } else {
        ptrdiff_t byte_stride =
            (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        for (int i = 0; i < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            const int32_t *src_base =
                (const int32_t *)src + (ptrdiff_t)i * (ptrdiff_t)stride;
            int32_t *dst_base =
                (int32_t *)dst + (ptrdiff_t)i * (ptrdiff_t)stride;

            vint32m1_t vs = __riscv_vlse32_v_i32m1(src_base, byte_stride, vl);
            vint32m1_t vd = __riscv_vlse32_v_i32m1(dst_base, byte_stride, vl);

            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vs, clip, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vs, low, vl);

            vint32m1_t vdps = __riscv_vadd_vv_i32m1(vd, vs, vl);
            vint32m1_t d_hi = __riscv_vsub_vx_i32m1(vdps, clip, vl);
            vint32m1_t d_lo = __riscv_vadd_vx_i32m1(vdps, clip, vl);

            vint32m1_t two_d = __riscv_vsll_vx_i32m1(vd, 1, vl);
            vint32m1_t three_d = __riscv_vadd_vv_i32m1(two_d, vd, vl);
            vint32m1_t t = __riscv_vadd_vv_i32m1(three_d, vs, vl);
            vint32m1_t sign = __riscv_vsra_vx_i32m1(t, 31, vl);
            vint32m1_t bias = __riscv_vand_vx_i32m1(sign, 3, vl);
            vint32m1_t t_adj = __riscv_vadd_vv_i32m1(t, bias, vl);
            vint32m1_t d_mid = __riscv_vsra_vx_i32m1(t_adj, 2, vl);

            vint32m1_t vout = d_mid;
            vout = __riscv_vmerge_vvm_i32m1(vout, d_hi, m_hi, vl);
            vout = __riscv_vmerge_vvm_i32m1(vout, d_lo, m_lo, vl);

            __riscv_vsse32_v_i32m1(dst_base, byte_stride, vout, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vout, vl);
            i += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl_max);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, vred, 1);
    return (int)sum;
}
