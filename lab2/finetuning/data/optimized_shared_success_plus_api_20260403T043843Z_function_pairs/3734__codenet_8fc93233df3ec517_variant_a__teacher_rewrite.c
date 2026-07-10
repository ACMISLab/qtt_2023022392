/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3734
 * Dataset record id: teacher::codenet_8fc93233df3ec517_variant_a::grounded_direct_v1
 * sample_id: codenet_8fc93233df3ec517_variant_a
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
int reduce_strided_clipped_diff(const int *a, const int *b, int n, int stride, int clip, int *argmax) {
    if (argmax) {
        *argmax = -1;
    }
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (clip < 0) {
        clip = -clip;
    }

    int sum = 0;
    int best_mag = -1;
    int best_idx = 0;

    for (int i = 0; i < n; i += stride) {
        int d = *(a + i) - *(b + i);

        if (d > clip) {
            d = clip;
        } else if (d < -clip) {
            d = -clip;
        }

        sum += d;

        int mag = (d < 0) ? -d : d;
        if (mag > best_mag || (mag == best_mag && d > 0)) {
            best_mag = mag;
            best_idx = i;
        }
    }

    if (argmax) {
        *argmax = best_idx;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_clipped_diff(const int *a, const int *b, int n, int stride, int clip, int *argmax)
{
    if (argmax) {
        *argmax = -1;
    }
    if (a == 0 || b == 0 || n <= 0) {
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }
    if (clip < 0) {
        clip = -clip;
    }

    const int clip_hi = clip;
    const int clip_lo = -clip;

    const long long nn = (long long)n;
    const long long ss = (long long)stride;
    const int count = (int)((nn + ss - 1) / ss);

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();

    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint64m2_t vbest_key = __riscv_vmv_v_x_u64m2(0, vlmax);

    const int32_t *a32 = (const int32_t *)a;
    const int32_t *b32 = (const int32_t *)b;

    for (int k = 0; k < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));

        const int32_t *pa = a32 + (ptrdiff_t)k * (ptrdiff_t)stride;
        const int32_t *pb = b32 + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t va = __riscv_vlse32_v_i32m1(pa, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(pb, byte_stride, vl);

        vint32m1_t d = __riscv_vsub_vv_i32m1(va, vb, vl);
        d = __riscv_vmin_vx_i32m1(d, clip_hi, vl);
        d = __riscv_vmax_vx_i32m1(d, clip_lo, vl);

        vsum = __riscv_vadd_vv_i32m1(vsum, d, vl);

        if (argmax) {
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(d, 0, vl);

            vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(d, 0, vl);
            vint32m1_t neg_d = __riscv_vneg_v_i32m1(d, vl);
            vint32m1_t mag_s = __riscv_vmerge_vvm_i32m1(d, neg_d, m_neg, vl);
            vuint32m1_t mag_u = __riscv_vreinterpret_v_i32m1_u32m1(mag_s);

            vuint32m1_t ones_u32 = __riscv_vmv_v_x_u32m1(1u, vl);
            vuint32m1_t zeros_u32 = __riscv_vmv_v_x_u32m1(0u, vl);
            vuint32m1_t sign_u = __riscv_vmerge_vvm_u32m1(zeros_u32, ones_u32, m_pos, vl);

            vuint32m1_t lane = __riscv_vid_v_u32m1(vl);
            lane = __riscv_vadd_vx_u32m1(lane, (uint32_t)k, vl);
            vuint32m1_t idx_u = __riscv_vmul_vx_u32m1(lane, (uint32_t)stride, vl);

            vint32m1_t idx_s = __riscv_vreinterpret_v_u32m1_i32m1(idx_u);
            vint32m1_t neg_idx_s = __riscv_vneg_v_i32m1(idx_s, vl);
            vint32m1_t t_s = __riscv_vmerge_vvm_i32m1(neg_idx_s, idx_s, m_pos, vl);

            vuint32m1_t t_bias_u =
                __riscv_vxor_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(t_s), 0x80000000u, vl);

            vuint64m2_t key = __riscv_vsll_vx_u64m2(__riscv_vzext_vf2_u64m2(mag_u, vl), 33, vl);

            vuint64m2_t sign64 = __riscv_vzext_vf2_u64m2(sign_u, vl);
            sign64 = __riscv_vsll_vx_u64m2(sign64, 32, vl);
            key = __riscv_vor_vv_u64m2(key, sign64, vl);

            vuint64m2_t t64 = __riscv_vzext_vf2_u64m2(t_bias_u, vl);
            key = __riscv_vor_vv_u64m2(key, t64, vl);

            vbest_key = __riscv_vmaxu_vv_u64m2(vbest_key, key, vl);
        }

        k += (int)vl;
    }

    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t sum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero32, vlmax);
    int32_t sum32 = __riscv_vmv_x_s_i32m1_i32(sum_red);

    if (argmax) {
        vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, 1);
        vuint64m1_t best_red = __riscv_vredmaxu_vs_u64m2_u64m1(vbest_key, vzero, vlmax);
        uint64_t best_key = __riscv_vmv_x_s_u64m1_u64(best_red);

        uint32_t t_bias = (uint32_t)best_key;
        uint32_t sign = (uint32_t)((best_key >> 32) & 1u);
        int32_t t = (int32_t)(t_bias ^ 0x80000000u);
        *argmax = sign ? (int)t : (int)(-t);
    }

    return (int)sum32;
}
