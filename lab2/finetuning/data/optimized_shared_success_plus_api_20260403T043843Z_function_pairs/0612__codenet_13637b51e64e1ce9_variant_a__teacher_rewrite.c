/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0612
 * Dataset record id: teacher::codenet_13637b51e64e1ce9_variant_a::typed_lane_retry_v1
 * sample_id: codenet_13637b51e64e1ce9_variant_a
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
int attenuate_strided_peaks(const float *signal, int n, float threshold, float *accum, unsigned char *active)
{
    int selected = 0;
    for (int i = 1; i < n; ++i) {
        if (active[i] && signal[i] >= threshold) {
            int step = i + 1;
            float delta = signal[i] * 0.2f;
            float local_sum = 0.0f;
            for (int j = i + step; j < n; j += step) {
                float updated = accum[j] - delta;
                if (signal[j] > signal[i]) {
                    updated += 0.05f * (signal[j] - signal[i]);
                }
                accum[j] = updated;
                local_sum += updated;
                if (updated < threshold) {
                    active[j] = 0;
                }
            }
            if (local_sum > 0.0f) {
                selected++;
            }
        }
    }
    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int attenuate_strided_peaks(const float *signal, int n, float threshold, float *accum, unsigned char *active)
{
    int selected = 0;
    for (int i = 1; i < n; ++i) {
        if (!active[i]) continue;
        float signal_i = signal[i];
        if (signal_i < threshold) continue;

        int step = i + 1;
        int start = i + step;
        if (start >= n) continue;

        float delta = signal_i * 0.2f;
        float local_sum = 0.0f;

        int count = (n - start + step - 1) / step;
        ptrdiff_t stride_f = (ptrdiff_t)step * (ptrdiff_t)sizeof(float);
        ptrdiff_t stride_b = (ptrdiff_t)step;

        for (int k = 0; k < count;) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(count - k));
            int base = start + k * step;

            const float *sigp = signal + base;
            float *accp = accum + base;
            unsigned char *actp = active + base;

            vfloat32m4_t vacc = __riscv_vlse32_v_f32m4(accp, stride_f, vl);
            vfloat32m4_t vupdated = __riscv_vfsub_vf_f32m4(vacc, delta, vl);

            vfloat32m4_t vsig = __riscv_vlse32_v_f32m4(sigp, stride_f, vl);
            vbool8_t m_gt = __riscv_vmfgt_vf_f32m4_b8(vsig, signal_i, vl);
            vfloat32m4_t vdiff = __riscv_vfsub_vf_f32m4(vsig, signal_i, vl);
            vfloat32m4_t vextra = __riscv_vfmul_vf_f32m4(vdiff, 0.05f, vl);
            vupdated = __riscv_vfadd_vv_f32m4_m(m_gt, vupdated, vextra, vl);

            __riscv_vsse32_v_f32m4(accp, stride_f, vupdated, vl);

            vfloat32m1_t vls = __riscv_vfmv_v_f_f32m1(local_sum, 1);
            vfloat32m1_t vres = __riscv_vfredosum_vs_f32m4_f32m1(vupdated, vls, vl);
            local_sum = __riscv_vfmv_f_s_f32m1_f32(vres);

            vbool8_t m_lt = __riscv_vmflt_vf_f32m4_b8(vupdated, threshold, vl);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1_m(m_lt, actp, stride_b, vzero, vl);

            k += (int)vl;
        }

        if (local_sum > 0.0f) selected++;
    }
    return selected;
}
