/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0434
 * Dataset record id: teacher::codenet_09f412c0a0749eb7_variant_a::grounded_direct_v1
 * sample_id: codenet_09f412c0a0749eb7_variant_a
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
int stride_gcd_masked_prefix(const int *src, int n, int stride, int cutoff, int *dst) {
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int g = 0;
    int reduced_sum = 0;

    while (idx < n) {
        long long raw = (long long)src[idx * stride];
        if (raw < 0) {
            raw = -raw;
        }
        if (raw > 2147483647LL) {
            raw = 2147483647LL;
        }
        int v = (int)raw;

        if (v != 0) {
            if (g == 0) {
                g = v;
            } else {
                int a = g;
                int b = v;
                while (a != b) {
                    if (a > b) {
                        a -= b;
                    } else {
                        b -= a;
                    }
                }
                g = a;
            }
        }

        if (g != 0 && v >= cutoff) {
            dst[idx] = g;
            reduced_sum += g;
        } else {
            dst[idx] = 0;
        }

        idx++;
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_masked_prefix(const int *src, int n, int stride, int cutoff, int *dst)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax64 = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax64);

    int idx = 0;
    uint32_t g_prev = 0;

    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        const int *base = src + (ptrdiff_t)idx * (ptrdiff_t)stride;

        vint32m1_t vraw = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vraw, 0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vraw, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vraw, vneg, m_neg, vl);
        vbool32_t m_still_neg = __riscv_vmslt_vx_i32m1_b32(vabs, 0, vl);
        vabs = __riscv_vmerge_vxm_i32m1(vabs, 2147483647, m_still_neg, vl);

        vuint32m1_t vvals = __riscv_vreinterpret_v_i32m1_u32m1(vabs);
        vuint32m1_t vpref = vvals;

        vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vuint32m1_t shifted = __riscv_vslideup_vx_u32m1(vzero_u32, vpref, offset, vl);
            vuint32m1_t a = vpref;
            vuint32m1_t b = shifted;
            for (;;) {
                vbool32_t m = __riscv_vmsne_vx_u32m1_b32(b, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                    break;
                }
                vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
            }
            vpref = a;
        }

        vuint32m1_t vgprev = __riscv_vmv_v_x_u32m1(g_prev, vl);
        {
            vuint32m1_t a = vpref;
            vuint32m1_t b = vgprev;
            for (;;) {
                vbool32_t m = __riscv_vmsne_vx_u32m1_b32(b, 0, vl);
                if (__riscv_vcpop_m_b32(m, vl) == 0) {
                    break;
                }
                vuint32m1_t r = __riscv_vremu_vv_u32m1(a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, m, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, m, vl);
            }
            vpref = a;
        }

        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vabs, cutoff, vl);
        vbool32_t m_gnz = __riscv_vmsne_vx_u32m1_b32(vpref, 0, vl);
        vbool32_t m_out = __riscv_vmand_mm_b32(m_ge, m_gnz, vl);

        vint32m1_t vg_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vpref);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vzero, vg_i32, m_out, vl);
        __riscv_vse32_v_i32m1(dst + idx, vout, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(vout, vl), vl);

        g_prev =
            __riscv_vmv_x_s_u32m1_u32(__riscv_vslidedown_vx_u32m1(vpref, (long)(vl - 1), vl));
        idx += (int)vl;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vreduced = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax64);
    int64_t total = 0;
    __riscv_vse64_v_i64m1(&total, vreduced, vl1);
    return (int)total;
}
