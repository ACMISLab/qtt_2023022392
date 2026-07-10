/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1804
 * Dataset record id: teacher::codenet_40df77fcf1f25709_variant_a::grounded_direct_v1
 * sample_id: codenet_40df77fcf1f25709_variant_a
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
void som_like_conditional_update(const float *samples, float *weights, int n, int features, int num_out, float lr, int sample_step) {
    if (samples == 0 || weights == 0 || n <= 0 || features <= 0 || num_out <= 0) {
        return;
    }
    if (sample_step < 1) {
        sample_step = 1;
    }

    for (int i = 0; i < n; i += sample_step) {
        const float *x = samples + i * features;
        int bmu = 0;
        float best_dist = 0.0f;

        for (int f = 0; f < features; ++f) {
            float diff = x[f] - weights[f];
            best_dist += diff * diff;
        }

        for (int o = 1; o < num_out; ++o) {
            const float *w = weights + o * features;
            float dist = 0.0f;
            for (int f = 0; f < features; ++f) {
                float diff = x[f] - w[f];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                bmu = o;
            }
        }

        for (int o = 0; o < num_out; ++o) {
            int gap = o - bmu;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap <= 1) {
                float local_lr = (gap == 0) ? lr : lr * 0.35f;
                float *w = weights + o * features;
                for (int f = 0; f < features; ++f) {
                    float delta = x[f] - w[f];
                    w[f] += local_lr * delta;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void som_like_conditional_update(const float *samples, float *weights, int n, int features, int num_out, float lr, int sample_step)
{
    if (samples == 0 || weights == 0 || n <= 0 || features <= 0 || num_out <= 0) {
        return;
    }
    if (sample_step < 1) {
        sample_step = 1;
    }

    for (int i = 0; i < n; i += sample_step) {
        const float *x = samples + i * features;
        int bmu = 0;
        float best_dist = 0.0f;

        for (int f = 0; f < features; ++f) {
            float diff = x[f] - weights[f];
            best_dist += diff * diff;
        }

        for (int o = 1; o < num_out; ++o) {
            const float *w = weights + o * features;
            float dist = 0.0f;
            for (int f = 0; f < features; ++f) {
                float diff = x[f] - w[f];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                bmu = o;
            }
        }

        for (int o = 0; o < num_out; ++o) {
            int gap = o - bmu;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap <= 1) {
                float local_lr = (gap == 0) ? lr : (lr * 0.35f);
                float *w = weights + o * features;

                for (int f = 0; f < features; ) {
                    size_t vl = __riscv_vsetvl_e32m4((size_t)(features - f));
                    vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + f, vl);
                    vfloat32m4_t vw = __riscv_vle32_v_f32m4(w + f, vl);
                    vfloat32m4_t vdelta = __riscv_vfsub_vv_f32m4(vx, vw, vl);
                    vfloat32m4_t vupd = __riscv_vfmul_vf_f32m4(vdelta, local_lr, vl);
                    vfloat32m4_t vnew = __riscv_vfadd_vv_f32m4(vw, vupd, vl);
                    __riscv_vse32_v_f32m4(w + f, vnew, vl);
                    f += (int)vl;
                }
            }
        }
    }
}
