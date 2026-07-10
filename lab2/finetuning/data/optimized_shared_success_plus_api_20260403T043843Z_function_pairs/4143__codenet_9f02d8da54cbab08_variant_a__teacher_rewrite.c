/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4143
 * Dataset record id: teacher::codenet_9f02d8da54cbab08_variant_a::grounded_direct_v1
 * sample_id: codenet_9f02d8da54cbab08_variant_a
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
int split_reduce_stride(int *arr, int n, int stride, int pivot, long long *sum_le, long long *sum_gt, int *equal_count)
{
    if (arr == 0 || sum_le == 0 || sum_gt == 0 || equal_count == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    int left = 0;
    int right = n - 1;
    long long le = 0;
    long long gt = 0;
    int eq = 0;

    while (left <= right) {
        while (left <= right) {
            int v = arr[left * stride];
            if (v > pivot) {
                break;
            }
            le += (long long)v;
            if (v == pivot) {
                eq++;
            }
            left++;
        }

        while (left <= right) {
            int v = arr[right * stride];
            if (v <= pivot) {
                break;
            }
            gt += (long long)v;
            right--;
        }

        if (left < right) {
            int li = left * stride;
            int ri = right * stride;
            int tmp = arr[li];
            arr[li] = arr[ri];
            arr[ri] = tmp;

            le += (long long)arr[li];
            if (arr[li] == pivot) {
                eq++;
            }
            gt += (long long)arr[ri];

            left++;
            right--;
        }
    }

    *sum_le = le;
    *sum_gt = gt;
    *equal_count = eq;
    return left;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_reduce_stride(int *arr, int n, int stride, int pivot, long long *sum_le, long long *sum_gt, int *equal_count)
{
    if (arr == 0 || sum_le == 0 || sum_gt == 0 || equal_count == 0 || n <= 0 || stride <= 0) {
        return -1;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vacc_all = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_gt = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t veq = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; i += (int)vlmax) {
        int remaining = n - i;
        uint32_t rem = (remaining < (int)vlmax) ? (uint32_t)remaining : (uint32_t)vlmax;
        vbool32_t m_valid = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

        int32_t *base = (int32_t *)(arr + (ptrdiff_t)i * stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_valid, base, byte_stride, vlmax);

        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(v, pivot, vlmax);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, pivot, vlmax);
        m_eq = __riscv_vmand_mm_b32(m_eq, m_valid, vlmax);
        m_gt = __riscv_vmand_mm_b32(m_gt, m_valid, vlmax);

        veq = __riscv_vadd_vx_i32m1_m(m_eq, veq, 1, vlmax);

        const vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vlmax);
        vacc_all = __riscv_vadd_vv_i64m2_m(m_valid, vacc_all, v64, vlmax);
        vacc_gt = __riscv_vadd_vv_i64m2_m(m_gt, vacc_gt, v64, vlmax);
    }

    __riscv_vsetvl_e64m2(vlmax);
    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vlmax);
    const long long total_sum =
        __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_all, vzero64, vlmax));
    const long long gt_sum =
        __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_gt, vzero64, vlmax));

    __riscv_vsetvl_e32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);
    const int eq = __riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(veq, vzero32, vlmax));

    *sum_gt = gt_sum;
    *sum_le = total_sum - gt_sum;
    *equal_count = eq;

    int left = 0;
    int right = n - 1;

    while (left <= right) {
        while (left <= right) {
            int v = arr[(ptrdiff_t)left * stride];
            if (v > pivot) {
                break;
            }
            left++;
        }

        while (left <= right) {
            int v = arr[(ptrdiff_t)right * stride];
            if (v <= pivot) {
                break;
            }
            right--;
        }

        if (left < right) {
            ptrdiff_t li = (ptrdiff_t)left * stride;
            ptrdiff_t ri = (ptrdiff_t)right * stride;

            int tmp = arr[li];
            arr[li] = arr[ri];
            arr[ri] = tmp;

            left++;
            right--;
        }
    }

    return left;
}
