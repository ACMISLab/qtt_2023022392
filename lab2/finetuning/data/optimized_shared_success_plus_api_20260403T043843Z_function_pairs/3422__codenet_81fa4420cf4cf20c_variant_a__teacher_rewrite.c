/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3422
 * Dataset record id: teacher::codenet_81fa4420cf4cf20c_variant_a::grounded_direct_v1
 * sample_id: codenet_81fa4420cf4cf20c_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int strided_residual_relaxation(float *signal, const float *target, int len,
                                const int *steps, int step_count,
                                float lr, float clip) {
    int updates = 0;

    if (!signal || !target || !steps || len <= 0 || step_count <= 0 || lr <= 0.0f) {
        return 0;
    }

    if (clip < 0.0f) {
        clip = -clip;
    }

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step <= 0) {
            continue;
        }

        for (int offset = 0; offset < step; ++offset) {
            float err_sum = 0.0f;
            float abs_sum = 0.0f;
            int count = 0;

            for (int i = offset; i < len; i += step) {
                float err = target[i] - signal[i];
                err_sum += err;
                abs_sum += (err >= 0.0f) ? err : -err;
                ++count;
            }

            if (count == 0) {
                continue;
            }

            float mean_err = err_sum / (float)count;
            float adaptive_clip = abs_sum / (float)count;
            if (adaptive_clip > clip) {
                adaptive_clip = clip;
            }

            for (int i = offset; i < len; i += step) {
                float *cur = signal + i;
                float correction = (target[i] - *cur) - mean_err;

                if (correction > adaptive_clip) {
                    correction = adaptive_clip;
                } else if (correction < -adaptive_clip) {
                    correction = -adaptive_clip;
                }

                float next = *cur + lr * correction;
                if ((correction > 0.0f && next > *cur) || (correction < 0.0f && next < *cur)) {
                    *cur = next;
                    ++updates;
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int strided_residual_relaxation(float *signal, const float *target, int len,
                               const int *steps, int step_count,
                               float lr, float clip)
{
    int updates = 0;

    if (!signal || !target || !steps || len <= 0 || step_count <= 0 || lr <= 0.0f) {
        return 0;
    }

    if (clip < 0.0f) {
        clip = -clip;
    }

    for (int s = 0; s < step_count; ++s) {
        int step = steps[s];
        if (step <= 0) {
            continue;
        }

        ptrdiff_t stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(float);

        for (int offset = 0; offset < step; ++offset) {
            if (offset >= len) {
                continue;
            }

            int count = 1 + (len - 1 - offset) / step;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vfloat32m1_t vsum_err = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vsum_abs = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            const float *pt = target + offset;
            const float *ps = signal + offset;
            int remaining = count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vfloat32m1_t vt = __riscv_vlse32_v_f32m1(pt, stride_bytes, vl);
                vfloat32m1_t vs = __riscv_vlse32_v_f32m1(ps, stride_bytes, vl);
                vfloat32m1_t verr = __riscv_vfsub_vv_f32m1(vt, vs, vl);
                vsum_err = __riscv_vfadd_vv_f32m1(vsum_err, verr, vl);
                vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(verr, vl);
                vsum_abs = __riscv_vfadd_vv_f32m1(vsum_abs, vabs, vl);

                pt += (ptrdiff_t)step * (ptrdiff_t)vl;
                ps += (ptrdiff_t)step * (ptrdiff_t)vl;
                remaining -= (int)vl;
            }

            __riscv_vsetvl_e32m1(vlmax);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t v_err_red = __riscv_vfredusum_vs_f32m1_f32m1(vsum_err, vzero, vlmax);
            vfloat32m1_t v_abs_red = __riscv_vfredusum_vs_f32m1_f32m1(vsum_abs, vzero, vlmax);
            float err_sum = __riscv_vfmv_f_s_f32m1_f32(v_err_red);
            float abs_sum = __riscv_vfmv_f_s_f32m1_f32(v_abs_red);

            float mean_err = err_sum / (float)count;
            float adaptive_clip = abs_sum / (float)count;
            if (adaptive_clip > clip) {
                adaptive_clip = clip;
            }

            size_t vcount_vlmax = vlmax;
            vint32m1_t vupdate_acc = __riscv_vmv_v_x_i32m1(0, vcount_vlmax);
            vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vcount_vlmax);

            pt = target + offset;
            float *pcur = signal + offset;
            remaining = count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vfloat32m1_t vt = __riscv_vlse32_v_f32m1(pt, stride_bytes, vl);
                vfloat32m1_t vs = __riscv_vlse32_v_f32m1(pcur, stride_bytes, vl);
                vfloat32m1_t verr = __riscv_vfsub_vv_f32m1(vt, vs, vl);
                vfloat32m1_t vcorr = __riscv_vfsub_vf_f32m1(verr, mean_err, vl);

                vbool32_t m_hi = __riscv_vmfgt_vf_f32m1_b32(vcorr, adaptive_clip, vl);
                vcorr = __riscv_vfmerge_vfm_f32m1(vcorr, adaptive_clip, m_hi, vl);

                float neg_clip = -adaptive_clip;
                vbool32_t m_lo = __riscv_vmflt_vf_f32m1_b32(vcorr, neg_clip, vl);
                vcorr = __riscv_vfmerge_vfm_f32m1(vcorr, neg_clip, m_lo, vl);

                vfloat32m1_t vdelta = __riscv_vfmul_vf_f32m1(vcorr, lr, vl);
                vfloat32m1_t vnext = __riscv_vfadd_vv_f32m1(vs, vdelta, vl);

                vbool32_t m_corr_pos = __riscv_vmfgt_vf_f32m1_b32(vcorr, 0.0f, vl);
                vbool32_t m_next_gt = __riscv_vmfgt_vv_f32m1_b32(vnext, vs, vl);
                vbool32_t m_pos = __riscv_vmand_mm_b32(m_corr_pos, m_next_gt, vl);

                vbool32_t m_corr_neg = __riscv_vmflt_vf_f32m1_b32(vcorr, 0.0f, vl);
                vbool32_t m_next_lt = __riscv_vmflt_vv_f32m1_b32(vnext, vs, vl);
                vbool32_t m_neg = __riscv_vmand_mm_b32(m_corr_neg, m_next_lt, vl);

                vbool32_t m_upd = __riscv_vmor_mm_b32(m_pos, m_neg, vl);

                if (step == 1) {
                    __riscv_vse32_v_f32m1_m(m_upd, pcur, vnext, vl);
                } else {
                    __riscv_vsse32_v_f32m1_m(m_upd, pcur, stride_bytes, vnext, vl);
                }

                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero_i, 1, m_upd, vl);
                vupdate_acc = __riscv_vadd_vv_i32m1(vupdate_acc, vinc, vl);

                pt += (ptrdiff_t)step * (ptrdiff_t)vl;
                pcur += (ptrdiff_t)step * (ptrdiff_t)vl;
                remaining -= (int)vl;
            }

            __riscv_vsetvl_e32m1(vcount_vlmax);
            vint32m1_t vupd_red = __riscv_vredsum_vs_i32m1_i32m1(vupdate_acc, vzero_i, vcount_vlmax);
            updates += __riscv_vmv_x_s_i32m1_i32(vupd_red);
        }
    }

    return updates;
}
