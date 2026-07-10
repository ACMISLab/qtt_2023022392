/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2789
 * Dataset record id: teacher::codenet_66c145c529d6e9c1_variant_a::grounded_direct_v1
 * sample_id: codenet_66c145c529d6e9c1_variant_a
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
int update_group_stats_strided(const float *values,
                               const int *group_id,
                               int length,
                               int stride,
                               int group_count,
                               float *group_min,
                               float *group_accum) {
    if (!values || !group_id || !group_min || !group_accum ||
        length <= 0 || stride <= 0 || group_count <= 0) {
        return 0;
    }

    int updated_groups = 0;

    for (int g = 0; g < group_count; ++g) {
        float local_min = group_min[g];
        float local_sum = 0.0f;
        int seen = 0;

        for (int i = g; i < length; i += stride) {
            if (group_id[i] != g) {
                continue;
            }

            float v = values[i];
            local_sum += v;

            if (!seen || v < local_min) {
                local_min = v;
            }
            seen = 1;
        }

        if (!seen) {
            continue;
        }

        group_accum[g] += local_sum;

        if (local_min < group_min[g]) {
            group_min[g] = local_min;
            ++updated_groups;
        }
    }

    return updated_groups;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_group_stats_strided(const float *values,
                               const int *group_id,
                               int length,
                               int stride,
                               int group_count,
                               float *group_min,
                               float *group_accum)
{
    if (!values || !group_id || !group_min || !group_accum || length <= 0 || stride <= 0 ||
        group_count <= 0) {
        return 0;
    }

    int updated_groups = 0;
    ptrdiff_t value_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    ptrdiff_t id_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int g = 0; g < group_count; ++g) {
        int remaining = 0;
        if (g < length) {
            remaining = 1 + (length - 1 - g) / stride;
        }
        if (remaining <= 0) {
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)remaining);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vmin = __riscv_vfmv_v_f_f32m1(__builtin_inff(), vlmax);

        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vlmax);
        vbool32_t seen_mask = __riscv_vmsne_vx_i32m1_b32(vzero_i, 0, vlmax);

        int base_index = g;
        int rem = remaining;
        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vfloat32m1_t vvals = __riscv_vlse32_v_f32m1(values + base_index, value_byte_stride, vl);
            vint32m1_t vids = __riscv_vlse32_v_i32m1(group_id + base_index, id_byte_stride, vl);

            vbool32_t mask = __riscv_vmseq_vx_i32m1_b32(vids, g, vl);
            seen_mask = __riscv_vmor_mm_b32(seen_mask, mask, vl);

            vsum = __riscv_vfadd_vv_f32m1_m(mask, vsum, vvals, vl);
            vmin = __riscv_vfmin_vv_f32m1_m(mask, vmin, vvals, vl);

            base_index += (int)vl * stride;
            rem -= (int)vl;
        }

        if (__riscv_vcpop_m_b32(seen_mask, vlmax) == 0) {
            continue;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t sum_vec = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
        float local_sum = __riscv_vfmv_f_s_f32m1_f32(sum_vec);

        vfloat32m1_t vinf = __riscv_vfmv_v_f_f32m1(__builtin_inff(), vlmax);
        vfloat32m1_t min_vec = __riscv_vfredmin_vs_f32m1_f32m1(vmin, vinf, vlmax);
        float local_min = __riscv_vfmv_f_s_f32m1_f32(min_vec);

        group_accum[g] += local_sum;
        if (local_min < group_min[g]) {
            group_min[g] = local_min;
            ++updated_groups;
        }
    }

    return updated_groups;
}
