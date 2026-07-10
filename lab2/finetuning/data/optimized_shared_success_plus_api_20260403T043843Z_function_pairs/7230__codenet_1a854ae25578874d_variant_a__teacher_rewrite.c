/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7230
 * Dataset record id: teacher::codenet_1a854ae25578874d_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1a854ae25578874d_variant_a
 * split: test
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
void som_train_epoch_scalar(const float *samples, float *weights, int sample_count, int features, int num_out, float base_lr) {
    if (!samples || !weights || sample_count <= 0 || features <= 0 || num_out <= 0 || base_lr <= 0.0f) {
        return;
    }

    for (int i = 0; i < sample_count; ++i) {
        const float *x = samples + i * features;
        int best_idx = 0;
        float best_dist = 0.0f;

        for (int f = 0; f < features; ++f) {
            float d = x[f] - weights[f];
            best_dist += d * d;
        }

        for (int out = 1; out < num_out; ++out) {
            const float *w = weights + out * features;
            float dist = 0.0f;
            for (int f = 0; f < features; ++f) {
                float d = x[f] - w[f];
                dist += d * d;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = out;
            }
        }

        float lr = base_lr / (1.0f + 0.03f * (float)i);
        float *winner = weights + best_idx * features;

        for (int f = 0; f < features; ++f) {
            float diff = x[f] - winner[f];
            if (diff >= 0.0f) {
                winner[f] += lr * diff;
            } else {
                winner[f] += 0.5f * lr * diff;
            }
        }

        int left = best_idx - 1;
        if (left >= 0) {
            float *w_left = weights + left * features;
            for (int f = 0; f < features; f += 2) {
                w_left[f] += 0.25f * lr * (x[f] - w_left[f]);
            }
        }

        int right = best_idx + 1;
        if (right < num_out) {
            float *w_right = weights + right * features;
            for (int f = 1; f < features; f += 2) {
                w_right[f] += 0.25f * lr * (x[f] - w_right[f]);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void som_train_epoch_scalar(const float *samples, float *weights, int sample_count, int features, int num_out, float base_lr)
{
    if (!samples || !weights || sample_count <= 0 || features <= 0 || num_out <= 0 || base_lr <= 0.0f) {
        return;
    }

    for (int i = 0; i < sample_count; ++i) {
        const float *x = samples + i * features;
        int best_idx = 0;
        float best_dist = 0.0f;
        {
            const float *w0 = weights;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)features);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            int f = 0;
            for (; f + (int)vlmax <= features; f += (int)vlmax) {
                vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + f, vlmax);
                vfloat32m1_t vw = __riscv_vle32_v_f32m1(w0 + f, vlmax);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vw, vlmax);
                vfloat32m1_t vdiff2 = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vdiff2, vlmax);
            }
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            best_dist = __riscv_vfmv_f_s_f32m1_f32(vred);
            for (; f < features; ++f) {
                float d = x[f] - w0[f];
                best_dist += d * d;
            }
        }

        for (int out = 1; out < num_out; ++out) {
            const float *w = weights + out * features;
            float dist = 0.0f;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)features);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            int f = 0;
            for (; f + (int)vlmax <= features; f += (int)vlmax) {
                vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + f, vlmax);
                vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + f, vlmax);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vw, vlmax);
                vfloat32m1_t vdiff2 = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vlmax);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vdiff2, vlmax);
            }
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            dist = __riscv_vfmv_f_s_f32m1_f32(vred);
            for (; f < features; ++f) {
                float d = x[f] - w[f];
                dist += d * d;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = out;
            }
        }

        float lr = base_lr / (1.0f + 0.03f * (float)i);
        float *winner = weights + best_idx * features;
        float half_lr = 0.5f * lr;

        for (int f = 0; f < features; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(features - f));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + f, vl);
            vfloat32m1_t vw = __riscv_vle32_v_f32m1(winner + f, vl);
            vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vw, vl);
            vbool32_t mpos = __riscv_vmfge_vf_f32m1_b32(vdiff, 0.0f, vl);
            vfloat32m1_t vneg = __riscv_vfmul_vf_f32m1(vdiff, half_lr, vl);
            vfloat32m1_t vpos = __riscv_vfmul_vf_f32m1(vdiff, lr, vl);
            vfloat32m1_t vscaled = __riscv_vmerge_vvm_f32m1(vneg, vpos, mpos, vl);
            vfloat32m1_t vnew = __riscv_vfadd_vv_f32m1(vw, vscaled, vl);
            __riscv_vse32_v_f32m1(winner + f, vnew, vl);
            f += (int)vl;
        }

        int left = best_idx - 1;
        if (left >= 0) {
            float *w_left = weights + left * features;
            float alpha = 0.25f * lr;
            ptrdiff_t stride = (ptrdiff_t)sizeof(float) * 2;
            int f = 0;
            while (f < features) {
                int count = (features - f + 1) / 2;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                vfloat32m1_t vx = __riscv_vlse32_v_f32m1(x + f, stride, vl);
                vfloat32m1_t vw = __riscv_vlse32_v_f32m1(w_left + f, stride, vl);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vw, vl);
                vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(vw, alpha, vdiff, vl);
                __riscv_vsse32_v_f32m1(w_left + f, stride, vout, vl);
                f += (int)vl * 2;
            }
        }

        int right = best_idx + 1;
        if (right < num_out) {
            float *w_right = weights + right * features;
            float alpha = 0.25f * lr;
            ptrdiff_t stride = (ptrdiff_t)sizeof(float) * 2;
            int f = 1;
            while (f < features) {
                int count = (features - f + 1) / 2;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                vfloat32m1_t vx = __riscv_vlse32_v_f32m1(x + f, stride, vl);
                vfloat32m1_t vw = __riscv_vlse32_v_f32m1(w_right + f, stride, vl);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vw, vl);
                vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(vw, alpha, vdiff, vl);
                __riscv_vsse32_v_f32m1(w_right + f, stride, vout, vl);
                f += (int)vl * 2;
            }
        }
    }
}
