/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3057
 * Dataset record id: teacher::codenet_722d29d24a5e1303_variant_a::grounded_direct_v1
 * sample_id: codenet_722d29d24a5e1303_variant_a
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
int mirror_stride_balance(int *arr, int n, int stride, int tolerance)
{
    if (arr == 0 || n <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = -tolerance;
    }

    int total_adjust = 0;
    for (int left = 0; left < n / 2; left += stride) {
        int right = n - 1 - left;
        int lv = arr[left];
        int rv = arr[right];
        int diff = lv - rv;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff > tolerance) {
            int shift = (diff - tolerance + 1) / 2;
            if (lv > rv) {
                arr[left] = lv - shift;
                arr[right] = rv + shift;
            } else {
                arr[left] = lv + shift;
                arr[right] = rv - shift;
            }
            total_adjust += shift;
        } else {
            int avg = (lv + rv) / 2;
            arr[left] = avg;
            arr[right] = avg;
            total_adjust += diff;
        }
    }

    return total_adjust;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mirror_stride_balance(int *arr, int n, int stride, int tolerance)
{
    if (arr == 0 || n <= 1) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (tolerance < 0) {
        tolerance = -tolerance;
    }

    int half = n / 2;
    int count = (half + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= count; i += (int)vlmax) {
        int left0 = i * stride;
        int right0 = n - 1 - left0;

        vint32m1_t vleft =
            __riscv_vlse32_v_i32m1((const int32_t *)(arr + left0), byte_stride, vlmax);
        vint32m1_t vright =
            __riscv_vlse32_v_i32m1((const int32_t *)(arr + right0), -byte_stride, vlmax);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vleft, vright, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vlmax);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vdiff, vneg, vlmax);

        vbool32_t mbig = __riscv_vmsgt_vx_i32m1_b32(vabs, tolerance, vlmax);

        vint32m1_t vshift = __riscv_vsub_vx_i32m1(vabs, tolerance, vlmax);
        vshift = __riscv_vadd_vx_i32m1(vshift, 1, vlmax);
        vshift = __riscv_vsra_vx_i32m1(vshift, 1, vlmax);

        vbool32_t mlv_gt = __riscv_vmsgt_vv_i32m1_b32(vleft, vright, vlmax);

        vint32m1_t left_sub = __riscv_vsub_vv_i32m1(vleft, vshift, vlmax);
        vint32m1_t left_add = __riscv_vadd_vv_i32m1(vleft, vshift, vlmax);
        vint32m1_t right_add = __riscv_vadd_vv_i32m1(vright, vshift, vlmax);
        vint32m1_t right_sub = __riscv_vsub_vv_i32m1(vright, vshift, vlmax);

        vint32m1_t left_big = __riscv_vmerge_vvm_i32m1(left_add, left_sub, mlv_gt, vlmax);
        vint32m1_t right_big = __riscv_vmerge_vvm_i32m1(right_sub, right_add, mlv_gt, vlmax);

        vint32m1_t sum_lr = __riscv_vadd_vv_i32m1(vleft, vright, vlmax);
        vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum_lr, 2, vlmax);

        vint32m1_t out_left = __riscv_vmerge_vvm_i32m1(avg, left_big, mbig, vlmax);
        vint32m1_t out_right = __riscv_vmerge_vvm_i32m1(avg, right_big, mbig, vlmax);

        __riscv_vsse32_v_i32m1((int32_t *)(arr + left0), byte_stride, out_left, vlmax);
        __riscv_vsse32_v_i32m1((int32_t *)(arr + right0), -byte_stride, out_right, vlmax);

        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vabs, vshift, mbig, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, vadj, vlmax);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vreduced = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int total_adjust = __riscv_vmv_x_s_i32m1_i32(vreduced);

    for (; i < count; ++i) {
        int left = i * stride;
        int right = n - 1 - left;
        int lv = arr[left];
        int rv = arr[right];
        int diff = lv - rv;
        if (diff < 0) {
            diff = -diff;
        }

        if (diff > tolerance) {
            int shift = (diff - tolerance + 1) / 2;
            if (lv > rv) {
                arr[left] = lv - shift;
                arr[right] = rv + shift;
            } else {
                arr[left] = lv + shift;
                arr[right] = rv - shift;
            }
            total_adjust += shift;
        } else {
            int avg = (lv + rv) / 2;
            arr[left] = avg;
            arr[right] = avg;
            total_adjust += diff;
        }
    }

    return total_adjust;
}
