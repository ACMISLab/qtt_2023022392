/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6557
 * Dataset record id: teacher::codenet_20c22621c7325c52_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_20c22621c7325c52_variant_a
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
int rebalance_backward_inversions(int *arr, int n, int stride, int max_passes, long long *residual_gap) {
    int pass = 0;
    int changed = 1;
    int updates = 0;
    long long gap_sum = 0;

    if (arr == 0 || n <= 1 || stride <= 0 || max_passes <= 0) {
        if (residual_gap != 0) {
            *residual_gap = 0;
        }
        return 0;
    }

    while (changed && pass < max_passes) {
        int lower_bound = pass * stride;
        changed = 0;

        for (int idx = (n - 1) * stride; idx > lower_bound; idx -= stride) {
            int prev = idx - stride;
            int left = arr[prev];
            int right = arr[idx];

            if (right < left) {
                int delta = left - right;
                int shift = (delta + 1) / 2;
                arr[prev] = left - shift;
                arr[idx] = right + shift;
                updates++;
                changed = 1;
            }
        }

        pass++;
    }

    for (int idx = stride; idx < n * stride; idx += stride) {
        int prev = idx - stride;
        if (arr[idx] < arr[prev]) {
            gap_sum += (long long)(arr[prev] - arr[idx]);
        }
    }

    if (residual_gap != 0) {
        *residual_gap = gap_sum;
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_backward_inversions(int *arr, int n, int stride, int max_passes, long long *residual_gap)
{
    int pass = 0;
    int changed = 1;
    int updates = 0;
    long long gap_sum = 0;

    if (arr == 0 || n <= 1 || stride <= 0 || max_passes <= 0) {
        if (residual_gap != 0) {
            *residual_gap = 0;
        }
        return 0;
    }

    while (changed && pass < max_passes) {
        int lower_bound = pass * stride;
        changed = 0;

        for (int idx = (n - 1) * stride; idx > lower_bound; idx -= stride) {
            int prev = idx - stride;
            int left = arr[prev];
            int right = arr[idx];

            if (right < left) {
                int delta = left - right;
                int shift = (delta + 1) / 2;
                arr[prev] = left - shift;
                arr[idx] = right + shift;
                updates++;
                changed = 1;
            }
        }

    pass++;
    }

    {
        int pair_count = n - 1;
        if (pair_count > 0) {
            const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)pair_count);
            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

            int base = 0;
            while (base < pair_count) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - base));
                const int32_t *left_base = (const int32_t *)(arr + (ptrdiff_t)base * (ptrdiff_t)stride);
                const int32_t *right_base = left_base + stride;

                const vint32m1_t vleft = __riscv_vlse32_v_i32m1(left_base, byte_stride, vl);
                const vint32m1_t vright = __riscv_vlse32_v_i32m1(right_base, byte_stride, vl);
                const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vleft, vright, vl);
                const vint32m1_t vpos = __riscv_vmax_vx_i32m1(vdiff, 0, vl);

                vsum = __riscv_vadd_vv_i64m2(vsum, __riscv_vwadd_vx_i64m2(vpos, 0, vl), vl);
                base += (int)vl;
            }

            __riscv_vsetvl_e64m2(vlmax);
            const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
            gap_sum = __riscv_vmv_x_s_i64m1_i64(__riscv_vredsum_vs_i64m2_i64m1(vsum, vzero64, vlmax));
        }
    }

    if (residual_gap != 0) {
        *residual_gap = gap_sum;
    }

    return updates;
}
