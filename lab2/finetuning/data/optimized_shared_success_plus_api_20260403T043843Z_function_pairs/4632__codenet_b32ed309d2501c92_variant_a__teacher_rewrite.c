/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4632
 * Dataset record id: teacher::codenet_b32ed309d2501c92_variant_a::grounded_direct_v1
 * sample_id: codenet_b32ed309d2501c92_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int masked_stride_reduce(const float *src, float *dst, int *mask, int n, int max_hop, int stride, float threshold, float *reduced_sum) {
    if (!src || !dst || !mask || !reduced_sum || n <= 0 || max_hop <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
        dst[i] = 0.0f;
    }
    mask[0] = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }
        if (src[i] < threshold) {
            mask[i] = 0;
            continue;
        }

        int hop = 1 + (i % max_hop);
        float pivot = src[i];
        for (int j = i + hop; j < n; j += hop) {
            if (src[j] <= pivot) {
                mask[j] = 0;
            } else {
                pivot = src[j];
            }
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < n; i += stride) {
        if (mask[i]) {
            float v = src[i] - threshold;
            dst[i] = v;
            sum += v;
        }
    }

    *reduced_sum = sum;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int masked_stride_reduce(const float *src, float *dst, int *mask, int n, int max_hop, int stride, float threshold, float *reduced_sum)
{
    if (!src || !dst || !mask || !reduced_sum || n <= 0 || max_hop <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
        dst[i] = 0.0f;
    }
    mask[0] = 0;

    for (int i = 1; i < n; ++i) {
        if (mask[i] == 0) {
            continue;
        }
        if (src[i] < threshold) {
            mask[i] = 0;
            continue;
        }

        int hop = 1 + (i % max_hop);
        float pivot = src[i];
        for (int j = i + hop; j < n; j += hop) {
            if (src[j] <= pivot) {
                mask[j] = 0;
            } else {
                pivot = src[j];
            }
        }
    }

    ptrdiff_t byte_stride_f = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    ptrdiff_t byte_stride_i = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int steps = (n + stride - 1) / stride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int s = 0;
    for (; s + (int)vlmax <= steps; s += (int)vlmax) {
        const float *src_base = src + (ptrdiff_t)s * (ptrdiff_t)stride;
        float *dst_base = dst + (ptrdiff_t)s * (ptrdiff_t)stride;
        const int *mask_base = mask + (ptrdiff_t)s * (ptrdiff_t)stride;

        vfloat32m1_t vsrc = __riscv_vlse32_v_f32m1(src_base, byte_stride_f, vlmax);
        vfloat32m1_t vval = __riscv_vfadd_vf_f32m1(vsrc, -threshold, vlmax);

        vint32m1_t vmask = __riscv_vlse32_v_i32m1(mask_base, byte_stride_i, vlmax);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vmask, 0, vlmax);

        __riscv_vsse32_v_f32m1_m(m, dst_base, byte_stride_f, vval, vlmax);
        vacc = __riscv_vfadd_vv_f32m1_m(m, vacc, vval, vlmax);
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    float sum = 0.0f;
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    __riscv_vse32_v_f32m1(&sum, vsum, vl1);

    for (; s < steps; ++s) {
        int idx = s * stride;
        if (mask[idx]) {
            float v = src[idx] - threshold;
            dst[idx] = v;
            sum += v;
        }
    }

    *reduced_sum = sum;
    return 0;
}
