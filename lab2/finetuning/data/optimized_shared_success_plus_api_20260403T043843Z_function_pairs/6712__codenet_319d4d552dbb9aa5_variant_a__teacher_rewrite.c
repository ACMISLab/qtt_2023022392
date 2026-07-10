/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6712
 * Dataset record id: teacher::codenet_319d4d552dbb9aa5_variant_a::grounded_direct_v1
 * sample_id: codenet_319d4d552dbb9aa5_variant_a
 * split: val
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
int reduce_strided_path(const int *next_idx, const float *values, int n, int start, int stride, float *out_sum)
{
    if (next_idx == 0 || values == 0 || out_sum == 0 || n <= 0 || stride <= 0 || start < 0 || start >= n)
        return -1;

    int slow = start;
    int fast = start;
    int visits = 0;
    float sum = 0.0f;

    while (slow >= 0 && slow < n && fast >= 0 && fast < n)
    {
        float v = *(values + slow * stride);
        if (v >= 0.0f)
            sum += v;
        else
            sum += 0.25f * v;

        slow = next_idx[slow];
        visits++;

        fast = next_idx[fast];
        if (fast < 0 || fast >= n)
            break;
        fast = next_idx[fast];

        if (slow == fast)
        {
            *out_sum = sum;
            return 1;
        }

        if (visits >= n)
            break;
    }

    *out_sum = sum;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_path(const int *next_idx, const float *values, int n, int start, int stride, float *out_sum)
{
    if (next_idx == 0 || values == 0 || out_sum == 0 || n <= 0 || stride <= 0 || start < 0 || start >= n)
        return -1;

    int slow = start;
    int fast = start;
    int visits = 0;
    float sum = 0.0f;

    ptrdiff_t stride_elems = (ptrdiff_t)stride;
    ptrdiff_t stride_bytes = stride_elems * (ptrdiff_t)sizeof(float);

    int have_cache = 0;
    int cached_idx = -1;
    float cached_v = 0.0f;
    float cached_qv = 0.0f;

    const float quarter = 0.25f;
    const size_t vl2 = __riscv_vsetvl_e32m1((size_t)2);

    while (slow >= 0 && slow < n && fast >= 0 && fast < n)
    {
        int slow_next = next_idx[slow];

        float v, qv;

        if (have_cache && cached_idx == slow)
        {
            v = cached_v;
            qv = cached_qv;
            have_cache = 0;
        }
        else
        {
            have_cache = 0;

            if (slow_next >= 0 && slow_next < n && vl2 == (size_t)2)
            {
                ptrdiff_t diff_elems = (ptrdiff_t)slow_next - (ptrdiff_t)slow;
                ptrdiff_t byte_stride = diff_elems * stride_bytes;
                const float *base = values + (ptrdiff_t)slow * stride_elems;

                vfloat32m1_t vp = __riscv_vlse32_v_f32m1(base, byte_stride, vl2);
                vfloat32m1_t vq = __riscv_vfmul_vf_f32m1(vp, quarter, vl2);

                v = __riscv_vfmv_f_s_f32m1_f32(vp);
                qv = __riscv_vfmv_f_s_f32m1_f32(vq);

                vfloat32m1_t vp1 = __riscv_vslidedown_vx_f32m1(vp, 1, vl2);
                vfloat32m1_t vq1 = __riscv_vslidedown_vx_f32m1(vq, 1, vl2);
                cached_idx = slow_next;
                cached_v = __riscv_vfmv_f_s_f32m1_f32(vp1);
                cached_qv = __riscv_vfmv_f_s_f32m1_f32(vq1);
                have_cache = 1;
            }
            else
            {
                v = *(values + (ptrdiff_t)slow * stride_elems);
                qv = quarter * v;
                if (slow_next >= 0 && slow_next < n)
                {
                    cached_idx = slow_next;
                    cached_v = *(values + (ptrdiff_t)slow_next * stride_elems);
                    cached_qv = quarter * cached_v;
                    have_cache = 1;
                }
            }
        }

        sum += (v >= 0.0f) ? v : qv;

        slow = slow_next;
        visits++;

        fast = next_idx[fast];
        if (fast < 0 || fast >= n)
            break;
        fast = next_idx[fast];

        if (slow == fast)
        {
            *out_sum = sum;
            return 1;
        }

        if (visits >= n)
            break;
    }

    *out_sum = sum;
    return 0;
}
