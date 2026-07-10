/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5206
 * Dataset record id: teacher::codenet_ce3ca0cd1974ee30_variant_a::grounded_direct_v1
 * sample_id: codenet_ce3ca0cd1974ee30_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int stride_midpoint_conditional_reduce(const float *src, float *dst, int n, int stride, float cutoff)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int sampled_count = 0;
    int pos = 0;
    while (pos < n) {
        sampled_count++;
        pos += stride;
    }

    int slow = 0;
    int fast = 0;
    while (fast + 1 < sampled_count) {
        slow++;
        fast += 2;
    }
    int mid_step = slow;

    float left_sum = 0.0f;
    float right_sum = 0.0f;
    int updates = 0;
    int step = 0;
    pos = 0;
    while (pos < n) {
        float v = src[pos];
        if (step <= mid_step) {
            left_sum += v;
        } else {
            right_sum += v;
        }

        if (v > cutoff) {
            float local_ref = (step <= mid_step) ? left_sum : right_sum;
            dst[pos] = v - 0.2f * local_ref;
            updates++;
        } else if ((step & 1) == 0) {
            dst[pos] = v + 0.05f * (left_sum - right_sum);
        } else {
            dst[pos] = v;
        }

        step++;
        pos += stride;
    }

    float bias = 0.0f;
    if (sampled_count > 0) {
        bias = (left_sum - right_sum) / (float)sampled_count;
    }

    step = 0;
    pos = 0;
    while (pos < n) {
        if (step > mid_step && dst[pos] < cutoff) {
            dst[pos] += bias;
        }
        step++;
        pos += stride;
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_midpoint_conditional_reduce(const float *src, float *dst, int n, int stride, float cutoff)
{
    if (src == 0 || dst == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int sampled_count = 0;
    int pos = 0;
    while (pos < n) {
        sampled_count++;
        pos += stride;
    }

    int slow = 0;
    int fast = 0;
    while (fast + 1 < sampled_count) {
        slow++;
        fast += 2;
    }
    int mid_step = slow;

    float left_sum = 0.0f;
    float right_sum = 0.0f;
    int updates = 0;

    int step = 0;
    pos = 0;
    while (pos < n) {
        float v = src[pos];

        if (step <= mid_step) {
            left_sum += v;
        } else {
            right_sum += v;
        }

        if (v > cutoff) {
            float local_ref = (step <= mid_step) ? left_sum : right_sum;
            dst[pos] = v - 0.2f * local_ref;
            updates++;
        } else if ((step & 1) == 0) {
            dst[pos] = v + 0.05f * (left_sum - right_sum);
        } else {
            dst[pos] = v;
        }

        step++;
        pos += stride;
    }

    float bias = 0.0f;
    if (sampled_count > 0) {
        bias = (left_sum - right_sum) / (float)sampled_count;
    }

    int start_step = mid_step + 1;
    if (start_step < sampled_count) {
        int remaining = sampled_count - start_step;
        int p = start_step * stride;

        if (stride == 1) {
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t vcur = __riscv_vle32_v_f32m1(dst + p, vl);
                vbool32_t m = __riscv_vmflt_vf_f32m1_b32(vcur, cutoff, vl);
                vfloat32m1_t vnew = __riscv_vfadd_vf_f32m1_m(m, vcur, bias, vl);
                __riscv_vse32_v_f32m1(dst + p, vnew, vl);
                p += (int)vl;
                remaining -= (int)vl;
            }
        } else {
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                float *dst_base = dst + (ptrdiff_t)p;
                vfloat32m1_t vcur = __riscv_vlse32_v_f32m1(dst_base, byte_stride, vl);
                vbool32_t m = __riscv_vmflt_vf_f32m1_b32(vcur, cutoff, vl);
                vfloat32m1_t vnew = __riscv_vfadd_vf_f32m1_m(m, vcur, bias, vl);
                __riscv_vsse32_v_f32m1(dst_base, byte_stride, vnew, vl);
                p += stride * (int)vl;
                remaining -= (int)vl;
            }
        }
    }

    return updates;
}
