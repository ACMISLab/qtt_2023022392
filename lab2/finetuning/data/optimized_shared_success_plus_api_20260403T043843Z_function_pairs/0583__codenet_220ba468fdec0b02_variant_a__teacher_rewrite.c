/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0583
 * Dataset record id: teacher::codenet_220ba468fdec0b02_variant_a::minimal_main_loop_v1
 * sample_id: codenet_220ba468fdec0b02_variant_a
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
int strided_prefix_adjusted_sum(const int *input, int *prefix, int n, int stride, int min_value, int max_step) {
    if (n <= 0 || stride <= 0 || max_step < 0) {
        return 0;
    }

    int running = 0;
    int adjustments = 0;

    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        int delta = input[idx];

        if (delta > max_step) {
            delta = max_step;
            adjustments++;
        } else if (delta < -max_step) {
            delta = -max_step;
            adjustments++;
        }

        running += delta;
        if (running < min_value) {
            running = min_value;
            adjustments++;
        }

        prefix[idx] = running;
    }

    return adjustments;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_prefix_adjusted_sum(const int *input, int *prefix, int n, int stride, int min_value, int max_step)
{
    if (n <= 0 || stride <= 0 || max_step < 0) {
        return 0;
    }

    int running = 0;
    int adjustments = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    {
        int delta = input[0];
        if (delta > max_step) {
            delta = max_step;
            adjustments++;
        } else if (delta < -max_step) {
            delta = -max_step;
            adjustments++;
        }

        running += delta;
        if (running < min_value) {
            running = min_value;
            adjustments++;
        }
        prefix[0] = running;
    }

    int i = 1;
    if (i >= n) {
        return adjustments;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)(n - i));
    vuint32m1_t vadj = __riscv_vmv_v_x_u32m1(0, vlmax);

    while (i < n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t vdelta0 =
            __riscv_vlse32_v_i32m1(input + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vint32m1_t vdelta = __riscv_vmin_vx_i32m1(vdelta0, max_step, vl);
        vdelta = __riscv_vmax_vx_i32m1(vdelta, -max_step, vl);
        const vbool32_t mclamp = __riscv_vmsne_vv_i32m1_b32(vdelta0, vdelta, vl);

        vint32m1_t vps = vdelta;
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            const vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vzero, vps, offset, vl);
            vps = __riscv_vadd_vv_i32m1(vps, vshift, vl);
        }

        vint32m1_t vminp = vps;
        const vint32m1_t vmaxinit = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            const vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vmaxinit, vminp, offset, vl);
            vminp = __riscv_vmin_vv_i32m1(vminp, vshift, vl);
        }

        const int t0 = running - min_value;
        const vint32m1_t vt0 = __riscv_vmv_v_x_i32m1(t0, vl);
        const vint32m1_t vmin_raw = __riscv_vadd_vv_i32m1(vt0, vminp, vl);
        const vint32m1_t vadj0 = __riscv_vmin_vv_i32m1(vmin_raw, vzero, vl);

        vint32m1_t vt = __riscv_vadd_vv_i32m1(vt0, vps, vl);
        vt = __riscv_vsub_vv_i32m1(vt, vadj0, vl);

        const vint32m1_t vrunning = __riscv_vadd_vx_i32m1(vt, min_value, vl);
        __riscv_vsse32_v_i32m1(prefix + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vrunning, vl);

        const vint32m1_t vt_prev = __riscv_vslide1up_vx_i32m1(vt, t0, vl);
        const vint32m1_t vraw = __riscv_vadd_vv_i32m1(vt_prev, vdelta, vl);
        const vbool32_t mfloor = __riscv_vmslt_vx_i32m1_b32(vraw, 0, vl);

        vadj = __riscv_vadd_vx_u32m1_m(mclamp, vadj, 1u, vl);
        vadj = __riscv_vadd_vx_u32m1_m(mfloor, vadj, 1u, vl);

        const vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vrunning, (long)(vl - 1), vl);
        __riscv_vse32_v_i32m1((int32_t *)&running, vlast, 1);

        i += (int)vl;
    }

    const vuint32m1_t vadj_red = __riscv_vredsum_vs_u32m1_u32m1(vadj, __riscv_vmv_v_x_u32m1(0, 1), vlmax);
    uint32_t adj_vec = 0;
    __riscv_vse32_v_u32m1(&adj_vec, vadj_red, 1);
    adjustments += (int)adj_vec;
    return adjustments;
}
