/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4751
 * Dataset record id: teacher::codenet_b8e152f165537b0c_variant_a::grounded_direct_v1
 * sample_id: codenet_b8e152f165537b0c_variant_a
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
int clamp_stride_to_running_min(int *arr, int n, int stride, int margin) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (margin < 0) {
        margin = 0;
    }

    int running_min = arr[0];
    int total_reduction = 0;

    for (int i = 0; i < n; i += stride) {
        int *p = arr + i;
        int v = *p;

        if (v < running_min) {
            running_min = v;
        } else {
            int limit = running_min + margin;
            if (v > limit) {
                total_reduction += v - limit;
                *p = limit;
            }
        }
    }

    return total_reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clamp_stride_to_running_min(int *arr, int n, int stride, int margin) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (margin < 0) {
        margin = 0;
    }

    int running_min = arr[0];
    int count = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        int *base = arr + (ptrdiff_t)k * (ptrdiff_t)stride;
        vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vint32m1_t pref = v;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t slid = __riscv_vslideup_vx_i32m1(pref, pref, shift, vl);
            pref = __riscv_vmin_vv_i32m1(pref, slid, vl);
        }

        vint32m1_t vrm = __riscv_vmv_v_x_i32m1(running_min, vl);
        vint32m1_t pref_incl = __riscv_vmin_vv_i32m1(pref, vrm, vl);
        vint32m1_t rmbefore = __riscv_vslideup_vx_i32m1(vrm, pref_incl, 1, vl);

        vint32m1_t vlimit = __riscv_vadd_vx_i32m1(rmbefore, margin, vl);
        vint32m1_t vnew = __riscv_vmin_vv_i32m1(v, vlimit, vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(v, vnew, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);
        __riscv_vsse32_v_i32m1(base, byte_stride, vnew, vl);

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(pref_incl, (size_t)(vl - 1), vl);
        running_min = __riscv_vmv_x_s_i32m1_i32(vlast);

        k += (int)vl;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int sum_buf[1];
    __riscv_vse32_v_i32m1(sum_buf, vred, 1);
    return sum_buf[0];
}
