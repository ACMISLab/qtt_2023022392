/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3618
 * Dataset record id: teacher::codenet_8ad0579fd2840455_variant_a::grounded_direct_v1
 * sample_id: codenet_8ad0579fd2840455_variant_a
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
int pivot_partition_reduce(int *arr, int n, int pivot, long long *sum_le, long long *sum_gt)
{
    int left = 0;
    int right = n - 1;
    long long le = 0;
    long long gt = 0;

    if (n <= 0) {
        if (sum_le) *sum_le = 0;
        if (sum_gt) *sum_gt = 0;
        return 0;
    }

    while (left <= right) {
        while (left <= right && arr[left] <= pivot) {
            left++;
        }
        while (left <= right && arr[right] > pivot) {
            right--;
        }
        if (left < right) {
            int tmp = arr[left];
            arr[left] = arr[right];
            arr[right] = tmp;
            left++;
            right--;
        }
    }

    int i = 0;
    while (i < left) {
        le += arr[i];
        i++;
    }
    while (i < n) {
        gt += arr[i];
        i++;
    }

    if (sum_le) *sum_le = le;
    if (sum_gt) *sum_gt = gt;
    return left;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pivot_partition_reduce(int *arr, int n, int pivot, long long *sum_le, long long *sum_gt)
{
    int left = 0;
    int right = n - 1;
    long long le = 0;
    long long gt = 0;

    if (n <= 0) {
        if (sum_le) *sum_le = 0;
        if (sum_gt) *sum_gt = 0;
        return 0;
    }

    while (left <= right) {
        while (left <= right && arr[left] <= pivot) {
            left++;
        }
        while (left <= right && arr[right] > pivot) {
            right--;
        }
        if (left < right) {
            int tmp = arr[left];
            arr[left] = arr[right];
            arr[right] = tmp;
            left++;
            right--;
        }
    }

    if (left > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)left);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < left) {
            unsigned int remaining = (unsigned int)(left - i);
            unsigned int lane_count = remaining < (unsigned int)vlmax ? remaining : (unsigned int)vlmax;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, lane_count, vlmax);

            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(arr + i), vlmax);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, v64, vlmax);
            i += (int)vlmax;
        }

        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
        int64_t sum = 0;
        __riscv_vse64_v_i64m1(&sum, vred, 1);
        le = (long long)sum;
    }

    if (left < n) {
        int len = n - left;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)len);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int i = 0;
        while (i < len) {
            unsigned int remaining = (unsigned int)(len - i);
            unsigned int lane_count = remaining < (unsigned int)vlmax ? remaining : (unsigned int)vlmax;
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, lane_count, vlmax);

            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(arr + left + i), vlmax);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, v64, vlmax);
            i += (int)vlmax;
        }

        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vlmax);
        int64_t sum = 0;
        __riscv_vse64_v_i64m1(&sum, vred, 1);
        gt = (long long)sum;
    }

    if (sum_le) *sum_le = le;
    if (sum_gt) *sum_gt = gt;
    return left;
}
