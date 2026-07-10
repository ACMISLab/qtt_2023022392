/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0309
 * Dataset record id: teacher::codenet_014fe638d91b2a30_variant_a::grounded_direct_v1
 * sample_id: codenet_014fe638d91b2a30_variant_a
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
int select_best_stride_window(const float *x, int n, int stride, int window, float threshold, float decay, float *out_score)
{
    if (x == 0 || out_score == 0 || n <= 0 || stride <= 0 || window <= 0 || window > n) {
        return -1;
    }

    float best = -3.402823466e+38F;
    int best_start = 0;

    for (int start = 0; start <= n - window; ++start) {
        float score = 0.0f;
        for (int k = 0; k < window; ++k) {
            float v = x[(start + k) * stride];
            if (v >= threshold) {
                score += v - threshold;
            } else {
                score -= (threshold - v) * (1.0f + decay * (float)k);
            }
        }
        if (score > best) {
            best = score;
            best_start = start;
        }
    }

    *out_score = best;
    return best_start * stride;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_best_stride_window(const float *x, int n, int stride, int window, float threshold, float decay, float *out_score)
{
    if (x == 0 || out_score == 0 || n <= 0 || stride <= 0 || window <= 0 || window > n) {
        return -1;
    }

    float best = -3.402823466e+38F;
    int best_start = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    for (int start = 0; start <= n - window; ++start) {
        float score = 0.0f;
        const float *base = x + (ptrdiff_t)start * stride;

        for (int k = 0; k < window; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(window - k));
            const float *ptr = base + (ptrdiff_t)k * stride;

            vfloat32m1_t vx = __riscv_vlse32_v_f32m1(ptr, byte_stride, vl);
            vfloat32m1_t vdelta = __riscv_vfsub_vf_f32m1(vx, threshold, vl);

            vbool32_t m_ge = __riscv_vmfge_vf_f32m1_b32(vx, threshold, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vkk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
            vfloat32m1_t vkf = __riscv_vfcvt_f_xu_v_f32m1(vkk, vl);
            vfloat32m1_t vtmp = __riscv_vfmul_vf_f32m1(vkf, decay, vl);
            vfloat32m1_t vfactor_neg = __riscv_vfadd_vf_f32m1(vtmp, 1.0f, vl);
            vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
            vfloat32m1_t vfactor = __riscv_vmerge_vvm_f32m1(vfactor_neg, vone, m_ge, vl);

            vfloat32m1_t vcontrib = __riscv_vfmul_vv_f32m1(vdelta, vfactor, vl);

            vfloat32m1_t vinit = __riscv_vfmv_v_f_f32m1(score, vl);
            vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vcontrib, vinit, vl);
            float tmp;
            __riscv_vse32_v_f32m1(&tmp, vred, 1);
            score = tmp;

            k += (int)vl;
        }

        if (score > best) {
            best = score;
            best_start = start;
        }
    }

    *out_score = best;
    return best_start * stride;
}
