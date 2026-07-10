/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2859
 * Dataset record id: teacher::codenet_69470a43990c0998_variant_a::grounded_direct_v1
 * sample_id: codenet_69470a43990c0998_variant_a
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
int partition_stride_conditional_reduce(int *data, int n, int pivot, int stride, long long *lower_sum, long long *upper_sum) {
    int left, right, tmp, boundary, idx;
    long long sum_low, sum_high;

    if (data == 0 || lower_sum == 0 || upper_sum == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    left = 0;
    right = n - 1;
    while (left <= right) {
        while (left <= right && data[left] < pivot) {
            left++;
        }
        while (left <= right && data[right] >= pivot) {
            right--;
        }
        if (left < right) {
            tmp = data[left];
            data[left] = data[right];
            data[right] = tmp;
            left++;
            right--;
        }
    }

    boundary = left;
    sum_low = 0;
    sum_high = 0;
    idx = 0;

    while (idx < n) {
        int *cell = data + idx;
        if (idx < boundary) {
            if ((*cell & 1) != 0) {
                *cell = *cell - 1;
            }
            sum_low += *cell;
        } else {
            if ((*cell & 1) == 0) {
                *cell = *cell + 1;
            }
            sum_high += *cell;
        }
        idx += stride;
    }

    *lower_sum = sum_low;
    *upper_sum = sum_high;
    return boundary;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_stride_conditional_reduce(int *data, int n, int pivot, int stride, long long *lower_sum, long long *upper_sum)
{
    int left, right, tmp, boundary;

    if (data == 0 || lower_sum == 0 || upper_sum == 0 || n <= 0) {
        return -1;
    }
    if (stride <= 0) {
        stride = 1;
    }

    left = 0;
    right = n - 1;
    while (left <= right) {
        while (left <= right && data[left] < pivot) {
            left++;
        }
        while (left <= right && data[right] >= pivot) {
            right--;
        }
        if (left < right) {
            tmp = data[left];
            data[left] = data[right];
            data[right] = tmp;
            left++;
            right--;
        }
    }

    boundary = left;
    int steps = (n + stride - 1) / stride;
    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)steps);
    vint64m2_t vacc_low = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m2_t vacc_high = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    int step = 0;
    int idx_base = 0;
    while (step < steps) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - step));

        int32_t *base_ptr = (int32_t *)(data + idx_base);
        vint32m1_t v = __riscv_vlse32_v_i32m1(base_ptr, stride_bytes, vl);

        vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        vuint32m1_t voff_u = __riscv_vmul_vx_u32m1(vid_u, (uint32_t)stride, vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(voff_u, (uint32_t)idx_base, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        vbool32_t m_low = __riscv_vmslt_vx_i32m1_b32(vidx, boundary, vl);
        vbool32_t m_high = __riscv_vmnot_m_b32(m_low, vl);

        vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
        vint32m1_t v_low_adj = __riscv_vsub_vv_i32m1(v, vlsb, vl);
        vint32m1_t vinc = __riscv_vxor_vx_i32m1(vlsb, 1, vl);
        vint32m1_t v_high_adj = __riscv_vadd_vv_i32m1(v, vinc, vl);

        vint32m1_t v_adj = __riscv_vmerge_vvm_i32m1(v_high_adj, v_low_adj, m_low, vl);
        __riscv_vsse32_v_i32m1(base_ptr, stride_bytes, v_adj, vl);

        vint32m1_t v_low_m = __riscv_vmerge_vvm_i32m1(vzero32, v_low_adj, m_low, vl);
        vint32m1_t v_high_m = __riscv_vmerge_vvm_i32m1(vzero32, v_high_adj, m_high, vl);
        vacc_low = __riscv_vwadd_wv_i64m2(vacc_low, v_low_m, vl);
        vacc_high = __riscv_vwadd_wv_i64m2(vacc_high, v_high_m, vl);

        step += (int)vl;
        idx_base += (int)vl * stride;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
    const long long sum_low =
        (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_low, vzero64, vl64));
    const long long sum_high =
        (long long)__riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vacc_high, vzero64, vl64));

    *lower_sum = sum_low;
    *upper_sum = sum_high;
    return boundary;
}
