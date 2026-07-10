/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3532
 * Dataset record id: teacher::codenet_87810083610851fc_variant_a::grounded_direct_v1
 * sample_id: codenet_87810083610851fc_variant_a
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
float kohonen_epoch_strided_conditional(const float *X, float *W, int num_samples, int num_out, int num_features, float alpha, int radius, int stride)
{
    if (!X || !W || num_samples <= 0 || num_out <= 0 || num_features <= 0) {
        return 0.0f;
    }
    if (alpha <= 0.0f) {
        return 0.0f;
    }
    if (radius < 0) {
        radius = 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    float total_delta = 0.0f;

    for (int sample = 0; sample < num_samples; ++sample) {
        const float *xrow = X + sample * num_features;
        int bmu = 0;
        float best_dist = 3.402823466e38f;

        for (int out = 0; out < num_out; ++out) {
            const float *wrow = W + out * num_features;
            float dist = 0.0f;

            for (int f = 0; f < num_features; f += stride) {
                float diff = xrow[f] - wrow[f];
                dist += diff * diff;
            }

            if (dist < best_dist) {
                best_dist = dist;
                bmu = out;
            }
        }

        int left = bmu - radius;
        int right = bmu + radius;
        if (left < 0) left = 0;
        if (right >= num_out) right = num_out - 1;

        for (int out = left; out <= right; ++out) {
            int d = out - bmu;
            if (d < 0) d = -d;

            float influence = 1.0f - (float)d / (float)(radius + 1);
            float lr = alpha * influence;
            float *wrow = W + out * num_features;

            int start = (sample + out) % stride;
            if (start >= num_features) {
                start %= num_features;
            }

            for (int f = start; f < num_features; f += stride) {
                float oldv = wrow[f];
                float err = xrow[f] - oldv;
                float abs_err = err < 0.0f ? -err : err;

                if (abs_err > 1e-6f || ((sample + out + f) & 1) == 0) {
                    float newv = oldv + lr * err;
                    float delta = newv - oldv;
                    total_delta += delta < 0.0f ? -delta : delta;
                    wrow[f] = newv;
                }
            }
        }
    }

    return total_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float kohonen_epoch_strided_conditional(const float *X, float *W, int num_samples, int num_out, int num_features, float alpha, int radius, int stride)
{
    if (!X || !W || num_samples <= 0 || num_out <= 0 || num_features <= 0) {
        return 0.0f;
    }
    if (alpha <= 0.0f) {
        return 0.0f;
    }
    if (radius < 0) {
        radius = 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    float total_delta = 0.0f;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    const float abs_thresh = 1e-6f;
    const int dist_count = (num_features + stride - 1) / stride;
    const size_t dist_vlmax = __riscv_vsetvl_e32m1((size_t)dist_count);
    const vfloat32m1_t vdist_zero = __riscv_vfmv_v_f_f32m1(0.0f, dist_vlmax);

    for (int sample = 0; sample < num_samples; ++sample) {
        const float *xrow = X + (ptrdiff_t)sample * (ptrdiff_t)num_features;
        int bmu = 0;
        float best_dist = 3.402823466e38f;

        for (int out = 0; out < num_out; ++out) {
            const float *wrow = W + (ptrdiff_t)out * (ptrdiff_t)num_features;
            vfloat32m1_t vacc = vdist_zero;
            int k = 0;
            int f0 = 0;
            while (k < dist_count) {
                int remaining = dist_count - k;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vfloat32m1_t vx = __riscv_vlse32_v_f32m1(xrow + f0, byte_stride, vl);
                vfloat32m1_t vw = __riscv_vlse32_v_f32m1(wrow + f0, byte_stride, vl);
                vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vw, vl);
                vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vsq, vl);

                k += (int)vl;
                f0 += (int)vl * stride;
            }

            vfloat32m1_t vreduced = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vdist_zero, dist_vlmax);
            float dist = __riscv_vfmv_f_s_f32m1_f32(vreduced);

            if (dist < best_dist) {
                best_dist = dist;
                bmu = out;
            }
        }

        int left = bmu - radius;
        int right = bmu + radius;
        if (left < 0) left = 0;
        if (right >= num_out) right = num_out - 1;

        float denom = (float)(radius + 1);
        for (int out = left; out <= right; ++out) {
            int d = out - bmu;
            if (d < 0) d = -d;

            float influence = 1.0f - (float)d / denom;
            float lr = alpha * influence;
            float *wrow = W + (ptrdiff_t)out * (ptrdiff_t)num_features;

            int start = (sample + out) % stride;
            if (start >= num_features) {
                start %= num_features;
            }

            int count = (num_features - start + stride - 1) / stride;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vfloat32m1_t vdelta_acc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            int k = 0;
            int f0 = start;
            while (k < count) {
                int remaining = count - k;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vfloat32m1_t vx = __riscv_vlse32_v_f32m1(xrow + f0, byte_stride, vl);
                vfloat32m1_t vold = __riscv_vlse32_v_f32m1(wrow + f0, byte_stride, vl);

                vfloat32m1_t verr = __riscv_vfsub_vv_f32m1(vx, vold, vl);
                vfloat32m1_t vabs_err = __riscv_vfabs_v_f32m1(verr, vl);
                vbool32_t m_abs = __riscv_vmfgt_vf_f32m1_b32(vabs_err, abs_thresh, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t voff = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
                vuint32m1_t vsum = __riscv_vadd_vx_u32m1(voff, (uint32_t)(sample + out + f0), vl);
                vuint32m1_t vpar = __riscv_vand_vx_u32m1(vsum, 1u, vl);
                vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);

                vbool32_t m_upd = __riscv_vmor_mm_b32(m_abs, m_even, vl);

                vfloat32m1_t vnew = __riscv_vfadd_vv_f32m1(vold, __riscv_vfmul_vf_f32m1(verr, lr, vl), vl);
                vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vold, vnew, m_upd, vl);
                __riscv_vsse32_v_f32m1(wrow + f0, byte_stride, vout, vl);

                vfloat32m1_t vdelta = __riscv_vfabs_v_f32m1(__riscv_vfsub_vv_f32m1(vnew, vold, vl), vl);
                vfloat32m1_t vdelta_m = __riscv_vmerge_vvm_f32m1(vzero, vdelta, m_upd, vl);
                vdelta_acc = __riscv_vfadd_vv_f32m1(vdelta_acc, vdelta_m, vl);

                k += (int)vl;
                f0 += (int)vl * stride;
            }

            vfloat32m1_t vdelta_red = __riscv_vfredusum_vs_f32m1_f32m1(vdelta_acc, vzero, vlmax);
            total_delta += __riscv_vfmv_f_s_f32m1_f32(vdelta_red);
        }
    }

    return total_delta;
}
