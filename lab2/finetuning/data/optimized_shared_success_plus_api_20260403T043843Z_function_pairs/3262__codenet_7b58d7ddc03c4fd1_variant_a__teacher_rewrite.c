/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3262
 * Dataset record id: teacher::codenet_7b58d7ddc03c4fd1_variant_a::grounded_direct_v1
 * sample_id: codenet_7b58d7ddc03c4fd1_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int partition_and_stride_reduce(int *arr, int n, int pivot, int stride,
                                long long *left_sum, long long *right_sum, long long *stride_balance)
{
    int i, j, k;
    long long lsum = 0;
    long long rsum = 0;
    long long sbal = 0;

    if (n <= 0 || arr == 0) {
        if (left_sum) *left_sum = 0;
        if (right_sum) *right_sum = 0;
        if (stride_balance) *stride_balance = 0;
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    i = 0;
    j = n - 1;
    while (i <= j) {
        while (i <= j && arr[i] < pivot) {
            lsum += arr[i];
            i++;
        }

        while (i <= j && arr[j] >= pivot) {
            rsum += arr[j];
            j--;
        }

        if (i < j) {
            int tmp = arr[i];
            arr[i] = arr[j];
            arr[j] = tmp;

            lsum += arr[i];
            rsum += arr[j];
            i++;
            j--;
        }
    }

    k = 0;
    while (k < n) {
        int v = arr[k];
        if (v < pivot) {
            sbal += v;
        } else {
            sbal -= v;
            if ((k / stride) % 2 == 1) {
                arr[k] = v - pivot;
            }
        }
        k += stride;
    }

    if (left_sum) *left_sum = lsum;
    if (right_sum) *right_sum = rsum;
    if (stride_balance) *stride_balance = sbal;

    return i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_and_stride_reduce(int *arr, int n, int pivot, int stride, long long *left_sum, long long *right_sum, long long *stride_balance)
{
    int i, j, k;
    long long lsum = 0;
    long long rsum = 0;
    long long sbal = 0;

    if (n <= 0 || arr == 0) {
        if (left_sum) *left_sum = 0;
        if (right_sum) *right_sum = 0;
        if (stride_balance) *stride_balance = 0;
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    i = 0;
    j = n - 1;
    while (i <= j) {
        while (i <= j && arr[i] < pivot) {
            lsum += arr[i];
            i++;
        }

        while (i <= j && arr[j] >= pivot) {
            rsum += arr[j];
            j--;
        }

        if (i < j) {
            int tmp = arr[i];
            arr[i] = arr[j];
            arr[j] = tmp;

            lsum += arr[i];
            rsum += arr[j];
            i++;
            j--;
        }
    }

    k = 0;
    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        const int steps = (n + stride - 1) / stride;
        if (steps > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int s = 0; s < steps; s += (int)vlmax) {
                size_t remaining = (size_t)(steps - s);
                vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

                int32_t *base = (int32_t *)(arr + (ptrdiff_t)s * (ptrdiff_t)stride);
                vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_valid, (const int32_t *)base, byte_stride, vlmax);

                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, pivot, vlmax);

                vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)s, vlmax);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vstep, 1u, vlmax);
                vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vlmax);
                vbool32_t m_update = __riscv_vmand_mm_b32(m_valid, __riscv_vmand_mm_b32(m_ge, m_odd, vlmax), vlmax);

                vint32m1_t v_new = __riscv_vsub_vx_i32m1(v, pivot, vlmax);
                vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v, v_new, m_update, vlmax);
                __riscv_vsse32_v_i32m1_m(m_valid, base, byte_stride, v_out, vlmax);

                vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vlmax);
                vint64m2_t vneg64 = __riscv_vneg_v_i64m2(v64, vlmax);
                vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(v64, vneg64, m_ge, vlmax);
                vacc = __riscv_vadd_vv_i64m2_m(m_valid, vacc, vcontrib, vlmax);
            }

            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
            sbal = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
        }
    }

    if (left_sum) *left_sum = lsum;
    if (right_sum) *right_sum = rsum;
    if (stride_balance) *stride_balance = sbal;

    return i;
}
