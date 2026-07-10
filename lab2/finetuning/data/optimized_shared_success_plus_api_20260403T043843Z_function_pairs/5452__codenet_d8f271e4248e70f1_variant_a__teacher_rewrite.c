/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5452
 * Dataset record id: teacher::codenet_d8f271e4248e70f1_variant_a::grounded_direct_v1
 * sample_id: codenet_d8f271e4248e70f1_variant_a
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
int filter_and_select_strided_l2(
    const float *centers,
    const float *sample,
    const float *feature_scale,
    float *dist_sq,
    unsigned char *keep_mask,
    int num_centers,
    int num_features,
    int center_stride,
    int sample_stride,
    float keep_threshold_sq)
{
    int i, k;
    int best_index = -1;
    float best_value = 0.0f;

    if (!centers || !sample || !dist_sq || !keep_mask ||
        num_centers <= 0 || num_features <= 0 ||
        center_stride < num_features || sample_stride <= 0) {
        return -1;
    }

    for (i = 0; i < num_centers; i++) {
        const float *c = centers + i * center_stride;
        float acc = 0.0f;

        for (k = 0; k < num_features; k++) {
            float diff = c[k] - sample[k * sample_stride];
            float scale = feature_scale ? feature_scale[k] : 1.0f;
            acc += (diff * diff) * scale;
        }

        dist_sq[i] = acc;
        if (acc <= keep_threshold_sq) {
            keep_mask[i] = 1;
            if (best_index < 0 || acc < best_value) {
                best_value = acc;
                best_index = i;
            }
        } else {
            keep_mask[i] = 0;
        }
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int filter_and_select_strided_l2(const float *centers, const float *sample,
                                 const float *feature_scale, float *dist_sq,
                                 unsigned char *keep_mask, int num_centers,
                                 int num_features, int center_stride,
                                 int sample_stride, float keep_threshold_sq)
{
    int best_index = -1;
    float best_value = 0.0f;

    if (!centers || !sample || !dist_sq || !keep_mask || num_centers <= 0 ||
        num_features <= 0 || center_stride < num_features || sample_stride <= 0) {
        return -1;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)num_features);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    const ptrdiff_t sample_stride_bytes =
        (ptrdiff_t)sample_stride * (ptrdiff_t)sizeof(float);

    for (int i = 0; i < num_centers; ++i) {
        const float *cptr = centers + (ptrdiff_t)i * center_stride;
        vfloat32m1_t vacc = vzero;

        if (sample_stride == 1) {
            const float *sptr = sample;
            if (feature_scale) {
                const float *fptr = feature_scale;
                int remaining = num_features;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t vc = __riscv_vle32_v_f32m1(cptr, vl);
                    vfloat32m1_t vs = __riscv_vle32_v_f32m1(sptr, vl);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vc, vs, vl);
                    vfloat32m1_t vterm = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                    vfloat32m1_t vscale = __riscv_vle32_v_f32m1(fptr, vl);
                    vterm = __riscv_vfmul_vv_f32m1(vterm, vscale, vl);
                    vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vterm, vl);

                    cptr += (ptrdiff_t)vl;
                    sptr += (ptrdiff_t)vl;
                    fptr += (ptrdiff_t)vl;
                    remaining -= (int)vl;
                }
            } else {
                int remaining = num_features;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t vc = __riscv_vle32_v_f32m1(cptr, vl);
                    vfloat32m1_t vs = __riscv_vle32_v_f32m1(sptr, vl);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vc, vs, vl);
                    vfloat32m1_t vterm = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                    vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vterm, vl);

                    cptr += (ptrdiff_t)vl;
                    sptr += (ptrdiff_t)vl;
                    remaining -= (int)vl;
                }
            }
        } else {
            const float *sptr = sample;
            if (feature_scale) {
                const float *fptr = feature_scale;
                int remaining = num_features;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t vc = __riscv_vle32_v_f32m1(cptr, vl);
                    vfloat32m1_t vs =
                        __riscv_vlse32_v_f32m1(sptr, sample_stride_bytes, vl);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vc, vs, vl);
                    vfloat32m1_t vterm = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                    vfloat32m1_t vscale = __riscv_vle32_v_f32m1(fptr, vl);
                    vterm = __riscv_vfmul_vv_f32m1(vterm, vscale, vl);
                    vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vterm, vl);

                    cptr += (ptrdiff_t)vl;
                    sptr += (ptrdiff_t)vl * sample_stride;
                    fptr += (ptrdiff_t)vl;
                    remaining -= (int)vl;
                }
            } else {
                int remaining = num_features;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vfloat32m1_t vc = __riscv_vle32_v_f32m1(cptr, vl);
                    vfloat32m1_t vs =
                        __riscv_vlse32_v_f32m1(sptr, sample_stride_bytes, vl);
                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vc, vs, vl);
                    vfloat32m1_t vterm = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                    vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vterm, vl);

                    cptr += (ptrdiff_t)vl;
                    sptr += (ptrdiff_t)vl * sample_stride;
                    remaining -= (int)vl;
                }
            }
        }

        vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float acc;
        __riscv_vse32_v_f32m1(&acc, vsum, 1);

        dist_sq[i] = acc;
        if (acc <= keep_threshold_sq) {
            keep_mask[i] = 1;
            if (best_index < 0 || acc < best_value) {
                best_value = acc;
                best_index = i;
            }
        } else {
            keep_mask[i] = 0;
        }
    }

    return best_index;
}
