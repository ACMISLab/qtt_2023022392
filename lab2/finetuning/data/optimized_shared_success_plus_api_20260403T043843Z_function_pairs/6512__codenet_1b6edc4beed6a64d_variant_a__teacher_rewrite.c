/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6512
 * Dataset record id: teacher::codenet_1b6edc4beed6a64d_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1b6edc4beed6a64d_variant_a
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
long long reduce_stride_gcd_and_accumulate(const int *arr, int n, int stride, int cutoff, long long *accum) {
    if (arr == 0 || accum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long g = 0;
    long long sum = 0;
    int idx = 0;

    while (idx < n) {
        long long v = (long long)arr[idx];
        if (v < 0) {
            v = -v;
        }

        if (v > cutoff) {
            sum += v;
        }

        if (v != 0) {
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
        }

        idx += stride;
    }

    *accum = sum;
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_stride_gcd_and_accumulate(const int *arr, int n, int stride, int cutoff, long long *accum)
{
    if (arr == 0 || accum == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const size_t count =
        (size_t)(((long long)n + (long long)stride - 1LL) / (long long)stride);

    size_t vlmax = __riscv_vsetvl_e32m1(count);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t gvec = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1(count - i);
        vint32m1_t v = __riscv_vlse32_v_i32m1(arr + i * (size_t)stride, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, __riscv_vneg_v_i32m1(v, vl), m_neg, vl);

        vbool32_t m_sel = __riscv_vmsgt_vx_i32m1_b32(vabs, cutoff, vl);
        vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vabs, m_sel, vl);
        vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vsext_vf2_i64m2(vsel, vl), vl);

        {
            vint32m1_t a = gvec;
            vint32m1_t b = vabs;
            vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            while (__riscv_vcpop_m_b32(active, vl) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vl);
                vint32m1_t anew = __riscv_vmerge_vvm_i32m1(a, b, active, vl);
                vint32m1_t bnew = __riscv_vmerge_vvm_i32m1(b, rem, active, vl);
                a = anew;
                b = bnew;
                active = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            }
            gvec = a;
        }

        i += vl;
    }

    const long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
    *accum = sum;

    {
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        for (size_t off = 1; off < vlmax; off <<= 1) {
            vint32m1_t shifted = __riscv_vslidedown_vx_i32m1(gvec, off, vlmax);
            vbool32_t mm = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)(vlmax - off), vlmax);
            shifted = __riscv_vmerge_vvm_i32m1(vzero, shifted, mm, vlmax);

            vint32m1_t a = gvec;
            vint32m1_t b = shifted;
            vbool32_t active = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
            while (__riscv_vcpop_m_b32(active, vlmax) != 0) {
                vint32m1_t rem = __riscv_vrem_vv_i32m1_m(active, a, b, vlmax);
                vint32m1_t anew = __riscv_vmerge_vvm_i32m1(a, b, active, vlmax);
                vint32m1_t bnew = __riscv_vmerge_vvm_i32m1(b, rem, active, vlmax);
                a = anew;
                b = bnew;
                active = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
            }
            gvec = __riscv_vmerge_vvm_i32m1(gvec, a, mm, vlmax);
        }
    }

    return (long long)__riscv_vmv_x_s_i32m1_i32(gvec);
}
