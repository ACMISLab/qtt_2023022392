/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4660
 * Dataset record id: teacher::codenet_b458e56b22deade0_variant_a::grounded_direct_v1
 * sample_id: codenet_b458e56b22deade0_variant_a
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
int accumulate_strided_unmarked(const float *values, int length, int stride,
                                const int *steps, int step_count,
                                int *marks, float cutoff, float *weighted_sum) {
    if (!values || !steps || !marks || !weighted_sum || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        marks[i] = 0;
    }
    marks[0] = 1;

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step < 2 || step >= length) {
            continue;
        }

        int start = (step > length / step) ? step : step * step;
        for (int j = start; j < length; j += step) {
            float v = values[j * stride];
            if (v >= cutoff) {
                marks[j] = 1;
            } else if (marks[j] == 0) {
                marks[j] = -1;
            }
        }
    }

    float sum = 0.0f;
    int kept = 0;
    for (int k = 1; k < length; ++k) {
        float v = values[k * stride];
        if (marks[k] == 0) {
            sum += v;
            ++kept;
        } else if (marks[k] < 0) {
            sum += 0.25f * v;
        }
    }

    *weighted_sum = sum;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_strided_unmarked(const float *values, int length, int stride,
                                const int *steps, int step_count,
                                int *marks, float cutoff, float *weighted_sum)
{
    if (!values || !steps || !marks || !weighted_sum || length <= 0 || stride <= 0) {
        return 0;
    }

    int32_t *marks32 = (int32_t *)marks;

    int i = 0;
    while (i < length) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(marks32 + i, vz, vl);
        i += (int)vl;
    }
    marks[0] = 1;

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step < 2 || step >= length) {
            continue;
        }

        int start = (step > length / step) ? step : step * step;
        for (int j = start; j < length; j += step) {
            float v = values[(long)j * stride];
            if (v >= cutoff) {
                marks[j] = 1;
            } else if (marks[j] == 0) {
                marks[j] = -1;
            }
        }
    }

    float sum = 0.0f;
    int kept = 0;

    if (length > 1) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vint32m1_t vkept = __riscv_vmv_v_x_i32m1(0, vlmax);

        long value_byte_stride = (long)stride * (long)sizeof(float);
        int k = 1;
        while (k < length) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(length - k));
            const float *base = values + (long)k * stride;

            vfloat32m1_t v = __riscv_vlse32_v_f32m1(base, value_byte_stride, vl);
            vint32m1_t vm = __riscv_vle32_v_i32m1(marks32 + k, vl);

            vbool32_t m0 = __riscv_vmseq_vx_i32m1_b32(vm, 0, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vm, 0, vl);

            vsum = __riscv_vfadd_vv_f32m1_tumu(m0, vsum, vsum, v, vl);
            vfloat32m1_t vq = __riscv_vfmul_vf_f32m1(v, 0.25f, vl);
            vsum = __riscv_vfadd_vv_f32m1_tumu(mneg, vsum, vsum, vq, vl);
            vkept = __riscv_vadd_vx_i32m1_tumu(m0, vkept, vkept, 1, vl);

            k += (int)vl;
        }

        vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred_f = __riscv_vfredosum_vs_f32m1_f32m1(vsum, vzero_f, vlmax);
        sum = __riscv_vfmv_f_s_f32m1_f32(vred_f);

        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred_i = __riscv_vredsum_vs_i32m1_i32m1(vkept, vzero_i, vlmax);
        kept = (int)__riscv_vmv_x_s_i32m1_i32(vred_i);
    }

    *weighted_sum = sum;
    return kept;
}
