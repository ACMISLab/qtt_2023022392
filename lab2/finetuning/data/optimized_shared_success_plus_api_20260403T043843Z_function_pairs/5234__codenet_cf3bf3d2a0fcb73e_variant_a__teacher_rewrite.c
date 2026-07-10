/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5234
 * Dataset record id: teacher::codenet_cf3bf3d2a0fcb73e_variant_a::grounded_direct_v1
 * sample_id: codenet_cf3bf3d2a0fcb73e_variant_a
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
int stride_conditional_reorder_reduce(int *arr, int n, int stride, int clamp_gap)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int moved_sum = 0;
    int phases = stride < 4 ? stride : 4;
    if (phases < 1) {
        phases = 1;
    }

    for (int phase = 0; phase < phases; ++phase) {
        for (int i = phase; i + stride < n; i += 2 * stride) {
            int *left = arr + i;
            int *right = left + stride;

            if (*left < *right) {
                int tmp = *left;
                *left = *right;
                *right = tmp;
                moved_sum += *left - *right;
            } else {
                int gap = *left - *right;
                if (gap > clamp_gap) {
                    int shift = (gap - clamp_gap) / 2;
                    *left -= shift;
                    *right += shift;
                    moved_sum += shift;
                }
            }
        }
    }

    int reduction = 0;
    for (int i = 0; i < n; i += stride) {
        reduction += arr[i];
    }

    return reduction + moved_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_conditional_reorder_reduce(int *arr, int n, int stride, int clamp_gap)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int phases = stride < 4 ? stride : 4;
    if (phases < 1) {
        phases = 1;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vmoved_acc = vzero;

    ptrdiff_t pair_byte_stride = (ptrdiff_t)(2 * stride) * (ptrdiff_t)sizeof(int);

    for (int phase = 0; phase < phases; ++phase) {
        int i = phase;
        while (i + stride < n) {
            int remaining_pairs = ((n - stride - 1 - i) / (2 * stride)) + 1;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining_pairs);

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(arr + i, pair_byte_stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(arr + i + stride, pair_byte_stride, vl);

            vbool32_t m_swap = __riscv_vmslt_vv_i32m1_b32(vleft, vright, vl);
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1_mu(m_swap, vzero, vright, vleft, vl);

            vint32m1_t vnew_left = __riscv_vadd_vv_i32m1(vleft, vdiff, vl);
            vint32m1_t vnew_right = __riscv_vsub_vv_i32m1(vright, vdiff, vl);

            vint32m1_t vgap = __riscv_vsub_vv_i32m1(vleft, vright, vl);
            vbool32_t m_gap = __riscv_vmsgt_vx_i32m1_b32(vgap, clamp_gap, vl);
            vbool32_t m_clamp = __riscv_vmand_mm_b32(m_gap, __riscv_vmnot_m_b32(m_swap, vl), vl);

            vint32m1_t vshift = __riscv_vsub_vx_i32m1_mu(m_clamp, vzero, vgap, clamp_gap, vl);
            vshift = __riscv_vsra_vx_i32m1(vshift, 1, vl);

            vnew_left = __riscv_vsub_vv_i32m1(vnew_left, vshift, vl);
            vnew_right = __riscv_vadd_vv_i32m1(vnew_right, vshift, vl);

            vmoved_acc = __riscv_vadd_vv_i32m1(vmoved_acc, __riscv_vadd_vv_i32m1(vdiff, vshift, vl), vl);

            __riscv_vsse32_v_i32m1(arr + i, pair_byte_stride, vnew_left, vl);
            __riscv_vsse32_v_i32m1(arr + i + stride, pair_byte_stride, vnew_right, vl);

            i += (int)vl * (2 * stride);
        }
    }

    vint32m1_t vreduce_acc = vzero;
    ptrdiff_t reduce_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int count = (n + stride - 1) / stride;

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        vint32m1_t vvals = __riscv_vlse32_v_i32m1(arr + idx * stride, reduce_byte_stride, vl);
        vreduce_acc = __riscv_vadd_vv_i32m1(vreduce_acc, vvals, vl);

        idx += (int)vl;
    }

    vint32m1_t vmoved_red = __riscv_vredsum_vs_i32m1_i32m1(vmoved_acc, vzero, vlmax);
    int moved_sum = __riscv_vmv_x_s_i32m1_i32(vmoved_red);

    vint32m1_t vreduce_red = __riscv_vredsum_vs_i32m1_i32m1(vreduce_acc, vzero, vlmax);
    int reduction = __riscv_vmv_x_s_i32m1_i32(vreduce_red);

    return reduction + moved_sum;
}
