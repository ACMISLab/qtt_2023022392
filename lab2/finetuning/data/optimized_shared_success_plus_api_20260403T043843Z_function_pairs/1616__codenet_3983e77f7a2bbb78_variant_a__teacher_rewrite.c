/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1616
 * Dataset record id: teacher::codenet_3983e77f7a2bbb78_variant_a::grounded_direct_v1
 * sample_id: codenet_3983e77f7a2bbb78_variant_a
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
long long stride_gcd_reduce_and_mask(int *arr, int n, int stride, long long min_abs)
{
    long long g = 0;
    int idx = 0;

    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    while (idx < n) {
        long long v = *(arr + idx);
        if (v < 0) {
            v = -v;
        }

        if (v >= min_abs && v != 0) {
            if (g == 0) {
                g = v;
            } else {
                long long a = g;
                long long b = v;
                while (b != 0) {
                    long long r = a % b;
                    a = b;
                    b = r;
                }
                g = a;
            }
            *(arr + idx) = (int)g;
        } else {
            *(arr + idx) = 0;
        }

        idx += stride;
    }

    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_gcd_reduce_and_mask(int *arr, int n, int stride, long long min_abs)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    unsigned int g = 0;

    unsigned int thr;
    if (min_abs <= 0) {
        thr = 0;
    } else if (min_abs > 2147483648LL) {
        thr = 0xFFFFFFFFu;
    } else {
        thr = (unsigned int)min_abs;
    }

    long byte_stride = (long)stride * (long)sizeof(int);

    int idx = 0;
    while (idx < n) {
        long long rem_ll = (long long)n - (long long)idx;
        if (rem_ll <= 0) break;
        unsigned long count =
            (unsigned long)((rem_ll + (long long)stride - 1LL) / (long long)stride);
        unsigned long vl = __riscv_vsetvl_e32m1(count);

        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
        vuint32m1_t vx =
            __riscv_vlse32_v_u32m1((const unsigned int *)(arr + idx), byte_stride, vl);

        vuint32m1_t sign1 = __riscv_vsrl_vx_u32m1(vx, 31, vl);
        vuint32m1_t negmask = __riscv_vsub_vv_u32m1(vzero, sign1, vl);
        vuint32m1_t x_xor = __riscv_vxor_vv_u32m1(vx, negmask, vl);
        vuint32m1_t vabs = __riscv_vsub_vv_u32m1(x_xor, negmask, vl);

        vbool32_t m_nonzero = __riscv_vmsne_vx_u32m1_b32(vabs, 0, vl);
        vbool32_t m_ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, thr, vl);
        vbool32_t m_qual = __riscv_vmand_mm_b32(m_nonzero, m_ge, vl);

        vuint32m1_t u = __riscv_vmerge_vvm_u32m1(vzero, vabs, m_qual, vl);

        vuint32m1_t pref = u;
        for (unsigned long offset = 1; offset < vl; offset <<= 1) {
            vuint32m1_t shifted = __riscv_vslideup_vx_u32m1(vzero, pref, offset, vl);

            vuint32m1_t a = pref;
            vuint32m1_t b = shifted;
            while (1) {
                vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0, vl);
                long first = __riscv_vfirst_m_b32(mb, vl);
                if (first < 0) break;
                vuint32m1_t r = __riscv_vremu_vv_u32m1_m(mb, a, b, vl);
                a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
                b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
            }
            pref = a;
        }

        vuint32m1_t gvec = __riscv_vmv_v_x_u32m1(g, vl);
        vuint32m1_t a = pref;
        vuint32m1_t b = gvec;
        while (1) {
            vbool32_t mb = __riscv_vmsne_vx_u32m1_b32(b, 0, vl);
            long first = __riscv_vfirst_m_b32(mb, vl);
            if (first < 0) break;
            vuint32m1_t r = __riscv_vremu_vv_u32m1_m(mb, a, b, vl);
            a = __riscv_vmerge_vvm_u32m1(a, b, mb, vl);
            b = __riscv_vmerge_vvm_u32m1(b, r, mb, vl);
        }

        vuint32m1_t out = __riscv_vmerge_vvm_u32m1(vzero, a, m_qual, vl);
        __riscv_vsse32_v_u32m1((unsigned int *)(arr + idx), byte_stride, out, vl);

        vuint32m1_t vlast = __riscv_vslidedown_vx_u32m1(pref, (unsigned long)(vl - 1), vl);
        unsigned int total_u = __riscv_vmv_x_s_u32m1_u32(vlast);

        unsigned int aa = g;
        unsigned int bb = total_u;
        while (bb != 0) {
            unsigned int rr = aa % bb;
            aa = bb;
            bb = rr;
        }
        g = aa;

        idx += stride * (int)vl;
    }

    return (long long)g;
}
