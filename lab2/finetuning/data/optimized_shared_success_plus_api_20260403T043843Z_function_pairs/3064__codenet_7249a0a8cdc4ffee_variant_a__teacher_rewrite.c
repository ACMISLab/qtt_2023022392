/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3064
 * Dataset record id: teacher::codenet_7249a0a8cdc4ffee_variant_a::grounded_direct_v1
 * sample_id: codenet_7249a0a8cdc4ffee_variant_a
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
int update_template_scores(const float *signal,
                           int signal_stride,
                           const float *templates,
                           int num_templates,
                           int num_features,
                           float *scores,
                           float decay,
                           float accept_margin)
{
    int best_index = -1;
    float best_score = 0.0f;

    for (int t = 0; t < num_templates; ++t) {
        const float *w = templates + t * num_features;
        float dist = 0.0f;

        for (int k = 0; k < num_features; ++k) {
            float diff = w[k] - signal[k * signal_stride];
            dist += diff * diff;
        }

        float blended = decay * scores[t] + (1.0f - decay) * dist;
        if (blended + accept_margin < scores[t]) {
            scores[t] = blended;
        } else {
            scores[t] = 0.5f * scores[t] + 0.5f * dist;
        }

        if (best_index < 0 || scores[t] < best_score) {
            best_score = scores[t];
            best_index = t;
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_template_scores(const float *signal, int signal_stride, const float *templates, int num_templates, int num_features, float *scores, float decay, float accept_margin)
{
    int best_index = -1;
    float best_score = 0.0f;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    const long signal_byte_stride = (long)signal_stride * (long)sizeof(float);

    for (int t = 0; t < num_templates; ++t) {
        float dist = 0.0f;

        if (num_features > 0) {
            const float *w = templates + (size_t)t * (size_t)num_features;
            vfloat32m1_t vsum = vzero;
            int k = 0;

            if (signal_stride == 1) {
                for (; k + (int)vlmax <= num_features; k += (int)vlmax) {
                    vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + k, vlmax);
                    vfloat32m1_t vs = __riscv_vle32_v_f32m1(signal + k, vlmax);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vw, vs, vlmax);
                    vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vsq, vlmax);
                }
            } else {
                for (; k + (int)vlmax <= num_features; k += (int)vlmax) {
                    vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + k, vlmax);
                    const float *sp = signal + (long)k * (long)signal_stride;
                    vfloat32m1_t vs = __riscv_vlse32_v_f32m1(sp, signal_byte_stride, vlmax);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vw, vs, vlmax);
                    vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, vsq, vlmax);
                }
            }

            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
            dist = __riscv_vfmv_f_s_f32m1_f32(vred);

            for (; k < num_features; ++k) {
                float s = signal_stride == 1 ? signal[k] : signal[(long)k * (long)signal_stride];
                float diff = w[k] - s;
                dist += diff * diff;
            }
        }

        float old_score = scores[t];
        float blended = decay * old_score + (1.0f - decay) * dist;
        if (blended + accept_margin < old_score) {
            scores[t] = blended;
        } else {
            scores[t] = 0.5f * old_score + 0.5f * dist;
        }

        if (best_index < 0 || scores[t] < best_score) {
            best_score = scores[t];
            best_index = t;
        }
    }

    return best_index;
}
