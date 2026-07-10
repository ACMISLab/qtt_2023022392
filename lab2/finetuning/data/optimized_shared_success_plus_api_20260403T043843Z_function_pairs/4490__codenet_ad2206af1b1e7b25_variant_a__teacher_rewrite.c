/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4490
 * Dataset record id: teacher::codenet_ad2206af1b1e7b25_variant_a::grounded_direct_v1
 * sample_id: codenet_ad2206af1b1e7b25_variant_a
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
int pack_masked_clamped_stride(const int *src, int n, int stride, unsigned int mask, int clamp_max, int *dst, long long *sum_out) {
    if (!src || !dst || !sum_out || n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int count = 0;
    long long total = 0;

    for (int i = 0; i < n; ++i) {
        int v = src[i * stride];
        if (mask & 1u) {
            if (v > 0) {
                dst[count] = (v > clamp_max) ? clamp_max : v;
            } else {
                dst[count] = 0;
            }
            total += (long long)dst[count] * (long long)(i + 1);
            ++count;
        } else if ((i & 1) == 0 && v < 0) {
            total -= (long long)v;
        }
        mask >>= 1;
    }

    *sum_out = total;
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pack_masked_clamped_stride(const int *src,
                              int n,
                              int stride,
                              unsigned int mask,
                              int clamp_max,
                              int *dst,
                              long long *sum_out)
{
    if (!src || !dst || !sum_out || n <= 0 || stride <= 0) {
        if (sum_out) {
            *sum_out = 0;
        }
        return 0;
    }

    int count = 0;
    long long total = 0;

    int i = 0;
    int scalar_end = n < 32 ? n : 32;
    for (; i < scalar_end; ++i) {
        int v = src[i * stride];
        if (mask & 1u) {
            int out = 0;
            if (v > 0) {
                out = (v > clamp_max) ? clamp_max : v;
            }
            dst[count] = out;
            total += (long long)out * (long long)(i + 1);
            ++count;
        } else if (((i & 1) == 0) && v < 0) {
            total -= (long long)v;
        }
        mask >>= 1;
    }

    if (i < n) {
        const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        const vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (; i < n; i += (int)vlmax) {
            size_t remaining = (size_t)(n - i);
            vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);

            const int *base = src + (long)i * (long)stride;
            vint32m1_t vsrc = __riscv_vlse32_v_i32m1_m(mactive, base, byte_stride, vlmax);

            vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vlmax);
            vbool32_t meven = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vlmax);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vsrc, 0, vlmax);

            vbool32_t mcontrib = __riscv_vmand_mm_b32(mactive, __riscv_vmand_mm_b32(meven, mneg, vlmax), vlmax);

            vint64m2_t vsrc64 = __riscv_vwcvt_x_x_v_i64m2(vsrc, vlmax);
            vint64m2_t vneg64 = __riscv_vsub_vv_i64m2(vzero64, vsrc64, vlmax);
            vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vzero64, vneg64, mcontrib, vlmax);
            vacc = __riscv_vadd_vv_i64m2(vacc, vcontrib, vlmax);
        }

        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
        int64_t tmp[1];
        __riscv_vse64_v_i64m1(tmp, vred, 1);
        total += (long long)tmp[0];
    }

    *sum_out = total;
    return count;
}
