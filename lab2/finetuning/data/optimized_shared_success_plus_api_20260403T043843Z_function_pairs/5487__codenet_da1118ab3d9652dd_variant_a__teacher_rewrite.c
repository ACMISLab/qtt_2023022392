/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5487
 * Dataset record id: teacher::codenet_da1118ab3d9652dd_variant_a::grounded_direct_v1
 * sample_id: codenet_da1118ab3d9652dd_variant_a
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
int rebalance_stride_window(int *values, int length, int stride, int threshold, long long *score) {
    if (!values || !score || length <= 0 || stride <= 0) {
        if (score) {
            *score = 0;
        }
        return 0;
    }

    int left = 0;
    int right = length - 1;
    int swaps = 0;
    long long local_score = 0;

    while (left < right) {
        while (left < right) {
            int v = values[left * stride];
            if (v > threshold) {
                break;
            }
            local_score += (long long)(threshold - v);
            left++;
        }

        while (left < right) {
            int v = values[right * stride];
            if (v <= threshold) {
                break;
            }
            local_score += (long long)(v - threshold);
            right--;
        }

        if (left < right) {
            int li = left * stride;
            int ri = right * stride;
            int tmp = values[li];
            values[li] = values[ri];
            values[ri] = tmp;
            local_score += (long long)(right - left);
            swaps++;
            left++;
            right--;
        }
    }

    int idx = 0;
    while (idx < length) {
        int pos = idx * stride;
        int cur = values[pos];
        if (cur < threshold - 32) {
            values[pos] = cur + 8;
        } else if (cur > threshold + 32) {
            values[pos] = cur - 8;
        }
        idx++;
    }

    *score = local_score;
    return swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rebalance_stride_window(int *values, int length, int stride, int threshold, long long *score)
{
    if (!values || !score || length <= 0 || stride <= 0) {
        if (score) {
            *score = 0;
        }
        return 0;
    }

    int left = 0;
    int right = length - 1;
    int swaps = 0;
    long long local_score = 0;

    while (left < right) {
        while (left < right) {
            int v = values[left * stride];
            if (v > threshold) {
                break;
            }
            local_score += (long long)(threshold - v);
            left++;
        }

        while (left < right) {
            int v = values[right * stride];
            if (v <= threshold) {
                break;
            }
            local_score += (long long)(v - threshold);
            right--;
        }

        if (left < right) {
            int li = left * stride;
            int ri = right * stride;
            int tmp = values[li];
            values[li] = values[ri];
            values[ri] = tmp;
            local_score += (long long)(right - left);
            swaps++;
            left++;
            right--;
        }
    }

    int low = threshold - 32;
    int high = threshold + 32;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int idx = 0; idx < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - idx));
        vint32m1_t vcur =
            __riscv_vlse32_v_i32m1(values + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vcur, low, vl);
        vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vcur, high, vl);

        vcur = __riscv_vadd_vx_i32m1_m(m_lt, vcur, 8, vl);
        vcur = __riscv_vsub_vx_i32m1_m(m_gt, vcur, 8, vl);

        __riscv_vsse32_v_i32m1(values + (ptrdiff_t)idx * (ptrdiff_t)stride, byte_stride, vcur, vl);
        idx += (int)vl;
    }

    *score = local_score;
    return swaps;
}
