/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4978
 * Dataset record id: teacher::codenet_c2df037789ed955f_variant_a::grounded_direct_v1
 * sample_id: codenet_c2df037789ed955f_variant_a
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
int stride_gcd_conditional_sum(const int *data, int n, int stride, int pivot, int *marks) {
    int i = 0;
    int total = 0;

    if (data == 0 || marks == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    while (i + stride < n) {
        int x = *(data + i);
        int y = *(data + i + stride);
        int g;

        if (x < 0) x = -x;
        if (y < 0) y = -y;

        if (x == 0) {
            g = y;
        } else if (y == 0) {
            g = x;
        } else {
            while (y != 0) {
                int d = x % y;
                x = y;
                y = d;
            }
            g = x;
        }

        if (g >= pivot) {
            total += g;
            *(marks + i) = 1;
        } else {
            total -= g;
            *(marks + i) = 0;
        }

        i += stride;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_gcd_conditional_sum(const int *data, int n, int stride, int pivot, int *marks)
{
    if (data == 0 || marks == 0 || n <= 1 || stride <= 0) {
        return 0;
    }

    int count = (n - 1) / stride;
    if (count <= 0) {
        return 0;
    }

    const long byte_stride = (long)stride * (long)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);
    int k = 0;

    while (k < count) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *xbase = data + (long)k * (long)stride;
        const int *ybase = data + (long)(k + 1) * (long)stride;
        vint32m1_t vx = __riscv_vlse32_v_i32m1(xbase, byte_stride, vl);
        vint32m1_t vy = __riscv_vlse32_v_i32m1(ybase, byte_stride, vl);

        const vint32m1_t xs = __riscv_vsra_vx_i32m1(vx, 31, vl);
        const vint32m1_t ys = __riscv_vsra_vx_i32m1(vy, 31, vl);
        vint32m1_t ax = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vx, xs, vl), xs, vl);
        vint32m1_t ay = __riscv_vsub_vv_i32m1(__riscv_vxor_vv_i32m1(vy, ys, vl), ys, vl);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(ay, 0, vl);
        while (__riscv_vcpop_m_b32(m, vl) != 0) {
            const vint32m1_t d = __riscv_vrem_vv_i32m1(ax, ay, vl);

            const vint32m1_t mask01 = __riscv_vadc_vxm_i32m1(vzero, 0, m, vl);
            const vint32m1_t maskall = __riscv_vneg_v_i32m1(mask01, vl);
            const vint32m1_t notmask = __riscv_vxor_vx_i32m1(maskall, -1, vl);

            ax = __riscv_vor_vv_i32m1(__riscv_vand_vv_i32m1(ax, notmask, vl),
                                     __riscv_vand_vv_i32m1(ay, maskall, vl), vl);
            ay = __riscv_vor_vv_i32m1(__riscv_vand_vv_i32m1(ay, notmask, vl),
                                     __riscv_vand_vv_i32m1(d, maskall, vl), vl);

            m = __riscv_vmsne_vx_i32m1_b32(ay, 0, vl);
        }

        const vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(ax, pivot, vl);
        const vint32m1_t mark_lt = __riscv_vadc_vxm_i32m1(vzero, 0, m_lt, vl);
        const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        const vint32m1_t vmarks = __riscv_vsub_vv_i32m1(vone, mark_lt, vl);
        __riscv_vsse32_v_i32m1(marks + (long)k * (long)stride, byte_stride, vmarks, vl);

        const vint32m1_t maskall_lt = __riscv_vneg_v_i32m1(mark_lt, vl);
        const vint32m1_t notmask_lt = __riscv_vxor_vx_i32m1(maskall_lt, -1, vl);
        const vint32m1_t vneg_g = __riscv_vneg_v_i32m1(ax, vl);
        const vint32m1_t vcontrib =
            __riscv_vor_vv_i32m1(__riscv_vand_vv_i32m1(ax, notmask_lt, vl),
                                 __riscv_vand_vv_i32m1(vneg_g, maskall_lt, vl), vl);
        vtotal = __riscv_vadd_vv_i32m1(vtotal, vcontrib, vl);

        k += (int)vl;
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
