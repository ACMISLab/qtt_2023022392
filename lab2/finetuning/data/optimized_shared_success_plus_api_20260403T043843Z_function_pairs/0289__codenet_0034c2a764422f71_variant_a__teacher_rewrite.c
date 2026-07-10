/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0289
 * Dataset record id: teacher::codenet_0034c2a764422f71_variant_a::grounded_direct_v1
 * sample_id: codenet_0034c2a764422f71_variant_a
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
long long adjust_strided_by_pair_gcd(const int *x, const int *y, int *dst, int n, int stride, int target) {
    int i = 0;
    long long l1_sum = 0;

    while (i < n) {
        int offset = i * stride;
        long long xv = (long long)x[offset];
        long long yv = (long long)y[offset];
        unsigned int a = (unsigned int)(xv < 0 ? -xv : xv);
        unsigned int b = (unsigned int)(yv < 0 ? -yv : yv);

        while (a != 0u && b != 0u) {
            if (a > b) {
                a %= b;
            } else {
                b %= a;
            }
        }

        int g = (int)(a + b);
        int updated = dst[offset];

        if (g >= target) {
            updated += g - target;
        } else {
            updated -= target - g;
        }

        if ((updated & 1) != 0) {
            updated += 1;
        }

        dst[offset] = updated;
        l1_sum += updated >= 0 ? (long long)updated : -(long long)updated;
        i++;
    }

    return l1_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long adjust_strided_by_pair_gcd(const int *x, const int *y, int *dst, int n, int stride, int target)
{
    int i = 0;
    long long l1_sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const int *x_base = x + (ptrdiff_t)i * (ptrdiff_t)stride;
        const int *y_base = y + (ptrdiff_t)i * (ptrdiff_t)stride;
        int *dst_base = dst + (ptrdiff_t)i * (ptrdiff_t)stride;

        vint32m1_t vx = __riscv_vlse32_v_i32m1(x_base, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(y_base, byte_stride, vl);

        vbool32_t xneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
        vbool32_t yneg = __riscv_vmslt_vx_i32m1_b32(vy, 0, vl);

        vuint32m1_t ux = __riscv_vreinterpret_v_i32m1_u32m1(vx);
        vuint32m1_t uy = __riscv_vreinterpret_v_i32m1_u32m1(vy);
        vuint32m1_t ux_neg = __riscv_vrsub_vx_u32m1(ux, 0, vl);
        vuint32m1_t uy_neg = __riscv_vrsub_vx_u32m1(uy, 0, vl);

        vuint32m1_t a = __riscv_vmerge_vvm_u32m1(ux, ux_neg, xneg, vl);
        vuint32m1_t b = __riscv_vmerge_vvm_u32m1(uy, uy_neg, yneg, vl);

        for (;;) {
            vbool32_t a_nz = __riscv_vmsne_vx_u32m1_b32(a, 0, vl);
            vbool32_t b_nz = __riscv_vmsne_vx_u32m1_b32(b, 0, vl);
            vbool32_t active = __riscv_vmand_mm_b32(a_nz, b_nz, vl);
            if (__riscv_vfirst_m_b32(active, vl) < 0) {
                break;
            }

            vbool32_t a_gt_b = __riscv_vmsgtu_vv_u32m1_b32(a, b, vl);
            vbool32_t do_a = __riscv_vmand_mm_b32(active, a_gt_b, vl);
            vbool32_t do_b = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(a_gt_b, vl), vl);

            a = __riscv_vremu_vv_u32m1_m(do_a, a, b, vl);
            b = __riscv_vremu_vv_u32m1_m(do_b, b, a, vl);
        }

        vuint32m1_t g_u = __riscv_vadd_vv_u32m1(a, b, vl);
        vint32m1_t g = __riscv_vreinterpret_v_u32m1_i32m1(g_u);

        vint32m1_t vdst = __riscv_vlse32_v_i32m1(dst_base, byte_stride, vl);
        vint32m1_t vdelta = __riscv_vsub_vx_i32m1(g, target, vl);
        vint32m1_t vupdated = __riscv_vadd_vv_i32m1(vdst, vdelta, vl);

        vint32m1_t voddbit = __riscv_vand_vx_i32m1(vupdated, 1, vl);
        vbool32_t odd = __riscv_vmsne_vx_i32m1_b32(voddbit, 0, vl);
        vupdated = __riscv_vadd_vx_i32m1_m(odd, vupdated, 1, vl);

        __riscv_vsse32_v_i32m1(dst_base, byte_stride, vupdated, vl);

        vbool32_t uneg = __riscv_vmslt_vx_i32m1_b32(vupdated, 0, vl);
        vuint32m1_t uupd = __riscv_vreinterpret_v_i32m1_u32m1(vupdated);
        vuint32m1_t uupd_neg = __riscv_vrsub_vx_u32m1(uupd, 0, vl);
        vuint32m1_t abs_u = __riscv_vmerge_vvm_u32m1(uupd, uupd_neg, uneg, vl);

        vuint64m2_t abs64 = __riscv_vwcvtu_x_x_v_u64m2(abs_u, vl);
        vuint64m1_t vzero = __riscv_vmv_v_x_u64m1(0, vl);
        vuint64m1_t vred = __riscv_vredsum_vs_u64m2_u64m1(abs64, vzero, vl);
        uint64_t partial = 0;
        __riscv_vse64_v_u64m1(&partial, vred, 1);
        l1_sum += (long long)partial;

        i += (int)vl;
    }

    return l1_sum;
}
