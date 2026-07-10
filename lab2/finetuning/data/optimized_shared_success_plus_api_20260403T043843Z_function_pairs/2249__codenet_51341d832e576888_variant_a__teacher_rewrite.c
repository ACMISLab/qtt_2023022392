/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2249
 * Dataset record id: teacher::codenet_51341d832e576888_variant_a::grounded_direct_v1
 * sample_id: codenet_51341d832e576888_variant_a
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
float split_stride_stat_score(const float *data, int n, int stride,
                              float *s1_mean, float *s1_variance,
                              float *s2_mean, float *s2_variance)
{
    if (data == 0 || s1_mean == 0 || s1_variance == 0 || s2_mean == 0 || s2_variance == 0 || n <= 0) {
        return 0.0f;
    }

    if (stride <= 0) {
        stride = 1;
    }

    float ref_mean = 0.0f;
    int ref_count = 0;
    for (int i = 0; i < n; i += stride) {
        ref_mean += data[i];
        ref_count++;
    }

    if (ref_count == 0) {
        *s1_mean = 0.0f;
        *s1_variance = 0.0f;
        *s2_mean = 0.0f;
        *s2_variance = 0.0f;
        return 0.0f;
    }

    ref_mean /= (float)ref_count;

    float mean_low = 0.0f, m2_low = 0.0f;
    float mean_high = 0.0f, m2_high = 0.0f;
    int cnt_low = 0, cnt_high = 0;
    float penalty = 0.0f;

    for (int i = 0; i < n; i += stride) {
        float v = data[i];
        if (v <= ref_mean) {
            cnt_low++;
            float d1 = v - mean_low;
            mean_low += d1 / (float)cnt_low;
            float d2 = v - mean_low;
            m2_low += d1 * d2;
            if (ref_mean - v > 1.0f) {
                penalty += 0.1f * (ref_mean - v);
            }
        } else {
            cnt_high++;
            float d1 = v - mean_high;
            mean_high += d1 / (float)cnt_high;
            float d2 = v - mean_high;
            m2_high += d1 * d2;
            if (v - ref_mean > 1.0f) {
                penalty += 0.1f * (v - ref_mean);
            }
        }
    }

    *s1_mean = (cnt_low > 0) ? mean_low : ref_mean;
    *s2_mean = (cnt_high > 0) ? mean_high : ref_mean;
    *s1_variance = (cnt_low > 1) ? (m2_low / (float)(cnt_low - 1)) : 0.0f;
    *s2_variance = (cnt_high > 1) ? (m2_high / (float)(cnt_high - 1)) : 0.0f;

    return (*s2_mean - *s1_mean) - penalty / (float)ref_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float split_stride_stat_score(const float *data, int n, int stride, float *s1_mean, float *s1_variance, float *s2_mean, float *s2_variance)
{
    if (data == 0 || s1_mean == 0 || s1_variance == 0 || s2_mean == 0 || s2_variance == 0 || n <= 0) {
        return 0.0f;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int ref_count = (n + stride - 1) / stride;
    if (ref_count <= 0) {
        *s1_mean = 0.0f;
        *s1_variance = 0.0f;
        *s2_mean = 0.0f;
        *s2_variance = 0.0f;
        return 0.0f;
    }

    const long byte_stride = (long)stride * (long)sizeof(float);
    const float *p = data;
    int done = 0;
    size_t vl = __riscv_vsetvl_e32m1((size_t)ref_count);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    while (done + (int)vl <= ref_count) {
        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(p, byte_stride, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vx, vl);
        p += (int)vl * stride;
        done += (int)vl;
    }
    int remaining = ref_count - done;
    if (remaining > 0) {
        size_t vl_tail = __riscv_vsetvl_e32m1((size_t)remaining);
        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(p, byte_stride, vl_tail);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vx, vl_tail);
    }
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
    float ref_mean = __riscv_vfmv_f_s_f32m1_f32(vred) / (float)ref_count;

    float mean_low = 0.0f, m2_low = 0.0f;
    float mean_high = 0.0f, m2_high = 0.0f;
    int cnt_low = 0, cnt_high = 0;
    float penalty = 0.0f;
    const float *p2 = data;
    for (int k = 0; k < ref_count; ++k) {
        float v = *p2;
        if (v <= ref_mean) {
            cnt_low++;
            float d1 = v - mean_low;
            mean_low += d1 / (float)cnt_low;
            float d2 = v - mean_low;
            m2_low += d1 * d2;
            if (ref_mean - v > 1.0f) {
                penalty += 0.1f * (ref_mean - v);
            }
        } else {
            cnt_high++;
            float d1 = v - mean_high;
            mean_high += d1 / (float)cnt_high;
            float d2 = v - mean_high;
            m2_high += d1 * d2;
            if (v - ref_mean > 1.0f) {
                penalty += 0.1f * (v - ref_mean);
            }
        }
        p2 += stride;
    }

    *s1_mean = (cnt_low > 0) ? mean_low : ref_mean;
    *s2_mean = (cnt_high > 0) ? mean_high : ref_mean;
    *s1_variance = (cnt_low > 1) ? (m2_low / (float)(cnt_low - 1)) : 0.0f;
    *s2_variance = (cnt_high > 1) ? (m2_high / (float)(cnt_high - 1)) : 0.0f;

    return (*s2_mean - *s1_mean) - penalty / (float)ref_count;
}
