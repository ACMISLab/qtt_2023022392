/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1405
 * Dataset record id: teacher::codenet_3280af6a68604885_variant_a::grounded_direct_v1
 * sample_id: codenet_3280af6a68604885_variant_a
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
int strided_clip_filter(const float *input, float *output, float *lane_state, int n, int stride, float alpha, float clip, float *energy_out)
{
    if (!input || !output || !lane_state || !energy_out || n <= 0 || stride <= 0) {
        if (energy_out) {
            *energy_out = 0.0f;
        }
        return 0;
    }

    int clipped = 0;
    float energy = 0.0f;

    for (int lane = 0; lane < stride; ++lane) {
        if (lane >= n) {
            break;
        }

        float acc = lane_state[lane];
        const float *src = input + lane;
        float *dst = output + lane;

        for (int idx = lane; idx < n; idx += stride) {
            float y = (*src) + alpha * acc;

            if (y > clip) {
                y = clip;
                clipped++;
            } else if (y < -clip) {
                y = -clip;
                clipped++;
            }

            if (idx != lane) {
                float prev = *(dst - stride);
                if ((y > 0.0f && prev < 0.0f) || (y < 0.0f && prev > 0.0f)) {
                    y = 0.5f * (y + prev);
                }
            }

            *dst = y;
            acc = y;
            energy += y * y;

            src += stride;
            dst += stride;
        }

        lane_state[lane] = acc;
    }

    *energy_out = energy;
    return clipped;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_clip_filter(const float *input, float *output, float *lane_state, int n, int stride, float alpha, float clip, float *energy_out)
{
    if (!input || !output || !lane_state || !energy_out || n <= 0 || stride <= 0) {
        if (energy_out) {
            *energy_out = 0.0f;
        }
        return 0;
    }

    int clipped = 0;
    float energy = 0.0f;

    int lanes = stride;
    if (lanes > n) {
        lanes = n;
    }

    for (int lane_base = 0; lane_base < lanes; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lanes - lane_base));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

        vfloat32m1_t vacc = __riscv_vle32_v_f32m1(lane_state + lane_base, vl);
        vfloat32m1_t venergy = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);

        int base_index = lane_base;
        int k = 0;
        while (base_index < n) {
            int remaining = n - base_index;
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)remaining, vl);

            vfloat32m1_t vx = __riscv_vle32_v_f32m1_m(m_active, input + base_index, vl);
            vfloat32m1_t vy = __riscv_vfmacc_vf_f32m1(vx, alpha, vacc, vl);

            vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(vy, clip, vl);
            vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vy, -clip, vl);

            m_gt = __riscv_vmand_mm_b32(m_gt, m_active, vl);
            m_lt = __riscv_vmand_mm_b32(m_lt, m_active, vl);
            clipped += (int)__riscv_vcpop_m_b32(m_gt, vl);
            clipped += (int)__riscv_vcpop_m_b32(m_lt, vl);

            vy = __riscv_vfmin_vf_f32m1(vy, clip, vl);
            vy = __riscv_vfmax_vf_f32m1(vy, -clip, vl);

            if (k != 0) {
                vbool32_t y_pos = __riscv_vmfgt_vf_f32m1_b32(vy, 0.0f, vl);
                vbool32_t y_neg = __riscv_vmflt_vf_f32m1_b32(vy, 0.0f, vl);
                vbool32_t p_pos = __riscv_vmfgt_vf_f32m1_b32(vacc, 0.0f, vl);
                vbool32_t p_neg = __riscv_vmflt_vf_f32m1_b32(vacc, 0.0f, vl);

                vbool32_t m1 = __riscv_vmand_mm_b32(y_pos, p_neg, vl);
                vbool32_t m2 = __riscv_vmand_mm_b32(y_neg, p_pos, vl);
                vbool32_t msc = __riscv_vmor_mm_b32(m1, m2, vl);
                msc = __riscv_vmand_mm_b32(msc, m_active, vl);

                vfloat32m1_t vavg = __riscv_vfadd_vv_f32m1(vy, vacc, vl);
                vavg = __riscv_vfmul_vf_f32m1(vavg, 0.5f, vl);
                vy = __riscv_vmerge_vvm_f32m1(vy, vavg, msc, vl);
            }

            __riscv_vse32_v_f32m1_m(m_active, output + base_index, vy, vl);
            vacc = __riscv_vmerge_vvm_f32m1(vacc, vy, m_active, vl);

            vfloat32m1_t vy2 = __riscv_vfmul_vv_f32m1(vy, vy, vl);
            vy2 = __riscv_vmerge_vvm_f32m1(vzero, vy2, m_active, vl);
            venergy = __riscv_vfadd_vv_f32m1(venergy, vy2, vl);

            base_index += stride;
            ++k;
        }

        __riscv_vse32_v_f32m1(lane_state + lane_base, vacc, vl);

        vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(venergy, vzero, vl);
        energy += __riscv_vfmv_f_s_f32m1_f32(vred);

        lane_base += (int)vl;
    }

    *energy_out = energy;
    return clipped;
}
