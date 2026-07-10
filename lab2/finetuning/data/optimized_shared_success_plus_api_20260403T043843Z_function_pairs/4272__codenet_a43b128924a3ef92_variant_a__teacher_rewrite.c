/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4272
 * Dataset record id: teacher::codenet_a43b128924a3ef92_variant_a::grounded_direct_v1
 * sample_id: codenet_a43b128924a3ef92_variant_a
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
int partition_stride_accumulate(int *array, int length, int pivot_index, int stride, long long *left_sum, long long *right_sum) {
    if (array == 0 || left_sum == 0 || right_sum == 0) {
        return -1;
    }
    if (length <= 0 || pivot_index < 0 || pivot_index >= length || stride <= 0) {
        *left_sum = 0;
        *right_sum = 0;
        return -1;
    }

    int pivot = array[pivot_index];
    int i = -1;
    int j = length;

    while (1) {
        do {
            i++;
        } while (i < length && array[i] < pivot);

        do {
            j--;
        } while (j >= 0 && array[j] > pivot);

        if (i >= j) {
            break;
        }

        int tmp = array[i];
        array[i] = array[j];
        array[j] = tmp;
    }

    long long lsum = 0;
    long long rsum = 0;
    int k = 0;

    while (k < length) {
        int *slot = array + k;
        int v = *slot;

        if (v <= pivot) {
            lsum += (long long)v;
            if ((k & 1) == 0) {
                *slot = v + 1;
            }
        } else {
            rsum += (long long)v;
            if ((k % 3) == 1) {
                *slot = v - 1;
            }
        }

        k += stride;
    }

    *left_sum = lsum;
    *right_sum = rsum;
    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_accumulate(int *array, int length, int pivot_index, int stride, long long *left_sum, long long *right_sum)
{
    if (array == 0 || left_sum == 0 || right_sum == 0) {
        return -1;
    }
    if (length <= 0 || pivot_index < 0 || pivot_index >= length || stride <= 0) {
        *left_sum = 0;
        *right_sum = 0;
        return -1;
    }

    int pivot = array[pivot_index];
    int i = -1;
    int j = length;

    while (1) {
        do {
            i++;
        } while (i < length && array[i] < pivot);

        do {
            j--;
        } while (j >= 0 && array[j] > pivot);

        if (i >= j) {
            break;
        }

        int tmp = array[i];
        array[i] = array[j];
        array[j] = tmp;
    }

    long long lsum = 0;
    long long rsum = 0;
    int k = 0;

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t count = (size_t)((length + stride - 1) / stride);
        size_t vlmax = __riscv_vsetvl_e32m1(count);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

        vint64m2_t vacc_left = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint64m2_t vacc_right = __riscv_vmv_v_x_i64m2(0, vlmax);

        while (k < length) {
            size_t remaining = (size_t)((length - k + stride - 1) / stride);
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vlmax);

            vint32m1_t v = __riscv_vlse32_v_i32m1_m(active, array + k, byte_stride, vlmax);
            vint32m1_t v_act = __riscv_vmerge_vvm_i32m1(vzero32, v, active, vlmax);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v_act, pivot, vlmax);
            vbool32_t m_right = __riscv_vmand_mm_b32(active, m_gt, vlmax);
            vbool32_t m_left =
                __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(m_gt, vlmax), vlmax);

            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v_act, vlmax);
            vacc_left = __riscv_vadd_vv_i64m2_m(m_left, vacc_left, v64, vlmax);
            vacc_right = __riscv_vadd_vv_i64m2_m(m_right, vacc_right, v64, vlmax);

            vuint32m1_t vidx =
                __riscv_vadd_vx_u32m1(__riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vlmax),
                                      (uint32_t)k, vlmax);

            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vidx, 1u, vlmax);
            vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vlmax);
            vbool32_t m_left_update = __riscv_vmand_mm_b32(m_left, m_even, vlmax);

            vuint32m1_t vmod3 = __riscv_vremu_vx_u32m1(vidx, 3u, vlmax);
            vbool32_t m_mod1 = __riscv_vmseq_vx_u32m1_b32(vmod3, 1u, vlmax);
            vbool32_t m_right_update = __riscv_vmand_mm_b32(m_right, m_mod1, vlmax);

            vint32m1_t vnew = v_act;
            vnew = __riscv_vadd_vx_i32m1_m(m_left_update, vnew, 1, vlmax);
            vnew = __riscv_vadd_vx_i32m1_m(m_right_update, vnew, -1, vlmax);

            __riscv_vsse32_v_i32m1_m(active, array + k, byte_stride, vnew, vlmax);

            k += (int)vlmax * stride;
        }

        lsum = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(
            vacc_left, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
        rsum = (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(
            vacc_right, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
    }

    *left_sum = lsum;
    *right_sum = rsum;
    return j;
}
