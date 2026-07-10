/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4793
 * Dataset record id: teacher::codenet_bac99f96c9ea758e_variant_a::grounded_direct_v1
 * sample_id: codenet_bac99f96c9ea758e_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int summarize_strided_block_variation(const float *data, int length, int stride, int block_size, float min_block_energy,
                                      float *top_energy_1, int *top_block_1,
                                      float *top_energy_2, int *top_block_2,
                                      float *total_energy)
{
    float best1 = -1.0f;
    float best2 = -1.0f;
    int idx1 = -1;
    int idx2 = -1;
    float energy_acc = 0.0f;
    int qualified_blocks = 0;

    if (!top_energy_1 || !top_block_1 || !top_energy_2 || !top_block_2 || !total_energy) {
        return 0;
    }

    *top_energy_1 = -1.0f;
    *top_block_1 = -1;
    *top_energy_2 = -1.0f;
    *top_block_2 = -1;
    *total_energy = 0.0f;

    if (!data || length <= 1 || stride <= 0 || block_size <= 1) {
        return 0;
    }

    int block_count = length / block_size;
    if (block_count <= 0) {
        return 0;
    }

    for (int b = 0; b < block_count; ++b) {
        int base = b * block_size;
        float block_energy = 0.0f;

        for (int j = 1; j < block_size; ++j) {
            float curr = data[(base + j) * stride];
            float prev = data[(base + j - 1) * stride];
            float delta = curr - prev;
            if (delta < 0.0f) {
                delta = -delta;
            }
            block_energy += delta;
        }

        energy_acc += block_energy;

        if (block_energy < min_block_energy) {
            continue;
        }

        ++qualified_blocks;

        if (block_energy > best1) {
            best2 = best1;
            idx2 = idx1;
            best1 = block_energy;
            idx1 = b;
        } else if (block_energy > best2) {
            best2 = block_energy;
            idx2 = b;
        }
    }

    *top_energy_1 = best1;
    *top_block_1 = idx1;
    *top_energy_2 = best2;
    *top_block_2 = idx2;
    *total_energy = energy_acc;
    return qualified_blocks;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_strided_block_variation(const float *data, int length, int stride, int block_size, float min_block_energy, float *top_energy_1, int *top_block_1, float *top_energy_2, int *top_block_2, float *total_energy)
{
    float best1 = -1.0f;
    float best2 = -1.0f;
    int idx1 = -1;
    int idx2 = -1;
    float energy_acc = 0.0f;
    int qualified_blocks = 0;

    if (!top_energy_1 || !top_block_1 || !top_energy_2 || !top_block_2 || !total_energy) {
        return 0;
    }

    *top_energy_1 = -1.0f;
    *top_block_1 = -1;
    *top_energy_2 = -1.0f;
    *top_block_2 = -1;
    *total_energy = 0.0f;

    if (!data || length <= 1 || stride <= 0 || block_size <= 1) {
        return 0;
    }

    {
        int block_count = length / block_size;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
        int b;

        if (block_count <= 0) {
            return 0;
        }

        for (b = 0; b < block_count; ++b) {
            int base = b * block_size;
            float block_energy = 0.0f;
            size_t remaining = (size_t)(block_size - 1);
            const float *prev_ptr = data + (ptrdiff_t)base * (ptrdiff_t)stride;
            const float *curr_ptr = prev_ptr + stride;

            size_t vlmax = __riscv_vsetvl_e32m1(remaining);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vfloat32m1_t vprev = __riscv_vlse32_v_f32m1(prev_ptr, byte_stride, vl);
                vfloat32m1_t vcurr = __riscv_vlse32_v_f32m1(curr_ptr, byte_stride, vl);
                vfloat32m1_t vdelta = __riscv_vfsub_vv_f32m1(vcurr, vprev, vl);
                vdelta = __riscv_vfabs_v_f32m1(vdelta, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vdelta, vl);

                prev_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
                curr_ptr += (ptrdiff_t)vl * (ptrdiff_t)stride;
                remaining -= vl;
            }

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            block_energy = __riscv_vfmv_f_s_f32m1_f32(vsum);

            energy_acc += block_energy;

            if (block_energy < min_block_energy) {
                continue;
            }

            ++qualified_blocks;

            if (block_energy > best1) {
                best2 = best1;
                idx2 = idx1;
                best1 = block_energy;
                idx1 = b;
            } else if (block_energy > best2) {
                best2 = block_energy;
                idx2 = b;
            }
        }
    }

    *top_energy_1 = best1;
    *top_block_1 = idx1;
    *top_energy_2 = best2;
    *top_block_2 = idx2;
    *total_energy = energy_acc;
    return qualified_blocks;
}
