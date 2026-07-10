/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5266
 * Dataset record id: teacher::codenet_d153e7547a783e29_variant_a::grounded_direct_v1
 * sample_id: codenet_d153e7547a783e29_variant_a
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
int strided_delta_gcd_reduce(const int *arr, int n, int stride, int min_delta, int *used_count)
{
    if (used_count != 0) {
        *used_count = 0;
    }
    if (arr == 0 || used_count == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int i = 0;
    int g = 0;
    int count = 0;

    while (i + stride < n) {
        int d = arr[i + stride] - arr[i];
        if (d < 0) {
            d = -d;
        }

        if (d >= min_delta && d != 0) {
            if (g == 0) {
                g = d;
            } else {
                int x = g;
                int y = d;
                while (y != 0) {
                    int r = x % y;
                    x = y;
                    y = r;
                }
                g = x;
            }
            count++;
        }

        i += stride;
    }

    *used_count = count;
    return g;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_delta_gcd_reduce(const int *arr, int n, int stride, int min_delta, int *used_count)
{
    if (used_count != 0) {
        *used_count = 0;
    }
    if (arr == 0 || used_count == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int pair_count = (n - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vg = vzero;
    vint32m1_t vcount = vzero;

    for (int idx = 0; idx < pair_count; idx += (int)vlmax) {
        size_t remaining = (size_t)(pair_count - idx);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
        const int *base0 = arr + (ptrdiff_t)idx * (ptrdiff_t)stride;
        const int *base1 = base0 + stride;

        vint32m1_t v0 = __riscv_vlse32_v_i32m1_m(m, base0, byte_stride, vlmax);
        vint32m1_t v1 = __riscv_vlse32_v_i32m1_m(m, base1, byte_stride, vlmax);
        v0 = __riscv_vmerge_vvm_i32m1(v0, vzero, m, vlmax);
        v1 = __riscv_vmerge_vvm_i32m1(v1, vzero, m, vlmax);

        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(v1, v0, vlmax);
        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdelta, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdelta, vlmax);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vneg, vdelta, mneg, vlmax);

        vbool32_t mnonzero = __riscv_vmsne_vx_i32m1_b32(vabs, 0, vlmax);
        vbool32_t mmin = __riscv_vmsge_vx_i32m1_b32(vabs, min_delta, vlmax);
        vbool32_t mqual = __riscv_vmand_mm_b32(mnonzero, mmin, vlmax);

        vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, mqual, vlmax);
        vcount = __riscv_vadd_vv_i32m1(vcount, vinc, vlmax);

        vint32m1_t vval = __riscv_vmerge_vvm_i32m1(vabs, vzero, mqual, vlmax);

        vint32m1_t a = vg;
        vint32m1_t b = vval;
        for (;;) {
            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vlmax);
            if (__riscv_vfirst_m_b32(mb, vlmax) < 0) {
                break;
            }
            vint32m1_t r = __riscv_vrem_vv_i32m1_m(mb, a, b, vlmax);
            a = __riscv_vmerge_vvm_i32m1(b, a, mb, vlmax);
            b = __riscv_vmerge_vvm_i32m1(r, b, mb, vlmax);
        }
        vg = a;
    }

    vint32m1_t vcount_red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
    int count = __riscv_vmv_x_s_i32m1_i32(vcount_red);

    for (size_t step = vlmax >> 1; step; step >>= 1) {
        size_t vl = __riscv_vsetvl_e32m1(step);
        vint32m1_t vshift = __riscv_vslidedown_vx_i32m1(vg, step, vl);
        vint32m1_t a = vg;
        vint32m1_t b = vshift;
        for (;;) {
            vbool32_t mb = __riscv_vmsne_vx_i32m1_b32(b, 0, vl);
            if (__riscv_vfirst_m_b32(mb, vl) < 0) {
                break;
            }
            vint32m1_t r = __riscv_vrem_vv_i32m1_m(mb, a, b, vl);
            a = __riscv_vmerge_vvm_i32m1(b, a, mb, vl);
            b = __riscv_vmerge_vvm_i32m1(r, b, mb, vl);
        }
        vg = a;
    }

    *used_count = count;
    return __riscv_vmv_x_s_i32m1_i32(vg);
}
