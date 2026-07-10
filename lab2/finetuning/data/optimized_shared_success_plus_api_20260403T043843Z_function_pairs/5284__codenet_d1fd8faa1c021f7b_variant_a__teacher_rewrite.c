/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5284
 * Dataset record id: teacher::codenet_d1fd8faa1c021f7b_variant_a::grounded_direct_v1
 * sample_id: codenet_d1fd8faa1c021f7b_variant_a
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
float update_strided_segment_state(const float *input, const float *weights, float *state, int segments, int width, int stride, float leak, float clip)
{
    float total = 0.0f;
    for (int s = 0; s < segments; ++s) {
        const float *segment = input + s * width * stride;
        float delta = 0.0f;

        for (int k = 0; k < width; ++k) {
            float sample = segment[k * stride] * weights[k];
            float diff = sample - state[s];
            if (diff >= 0.0f) {
                delta += diff;
            } else {
                delta += leak * diff;
            }
        }

        state[s] += 0.2f * delta;
        if (state[s] > clip) {
            state[s] = clip;
        } else if (state[s] < -clip) {
            state[s] = -clip;
        }

        total += state[s];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float update_strided_segment_state(const float *input, const float *weights, float *state, int segments, int width, int stride, float leak, float clip)
{
    if (segments <= 0) {
        return 0.0f;
    }

    const float alpha = 0.2f;
    const ptrdiff_t seg_elems = (ptrdiff_t)width * (ptrdiff_t)stride;
    const ptrdiff_t segment_stride_bytes = seg_elems * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)segments);
    size_t vec_len = ((size_t)segments / vlmax) * vlmax;

    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (size_t s = 0; s < vec_len; s += vlmax) {
        const float *segment0 = input + (ptrdiff_t)s * seg_elems;
        vfloat32m1_t vstate = __riscv_vle32_v_f32m1(state + s, vlmax);
        vfloat32m1_t vneg_state = __riscv_vfmul_vf_f32m1(vstate, -1.0f, vlmax);
        vfloat32m1_t vdelta = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        for (int k = 0; k < width; ++k) {
            const float *base = segment0 + (ptrdiff_t)k * stride;
            vfloat32m1_t vin = __riscv_vlse32_v_f32m1(base, segment_stride_bytes, vlmax);
            vfloat32m1_t vsample = __riscv_vfmul_vf_f32m1(vin, weights[k], vlmax);
            vfloat32m1_t vdiff = __riscv_vfadd_vv_f32m1(vsample, vneg_state, vlmax);

            vbool32_t mneg = __riscv_vmflt_vf_f32m1_b32(vdiff, 0.0f, vlmax);
            vfloat32m1_t vterm = __riscv_vfmul_vf_f32m1_m(mneg, vdiff, leak, vlmax);
            vdelta = __riscv_vfadd_vv_f32m1(vdelta, vterm, vlmax);
        }

        vfloat32m1_t vupd = __riscv_vfmul_vf_f32m1(vdelta, alpha, vlmax);
        vupd = __riscv_vfadd_vv_f32m1(vstate, vupd, vlmax);

        vupd = __riscv_vfmin_vf_f32m1(vupd, clip, vlmax);
        vupd = __riscv_vfmax_vf_f32m1(vupd, -clip, vlmax);

        __riscv_vse32_v_f32m1(state + s, vupd, vlmax);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vupd, vlmax);
    }

    vfloat32m1_t vsum0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vsum_s = __riscv_vfredosum_vs_f32m1_f32m1(vsum, vsum0, vlmax);
    float total = __riscv_vfmv_f_s_f32m1_f32(vsum_s);

    for (int s = (int)vec_len; s < segments; ++s) {
        const float *segment = input + (ptrdiff_t)s * seg_elems;
        float delta = 0.0f;
        float st = state[s];

        for (int k = 0; k < width; ++k) {
            float sample = segment[(ptrdiff_t)k * stride] * weights[k];
            float diff = sample - st;
            if (diff >= 0.0f) {
                delta += diff;
            } else {
                delta += leak * diff;
            }
        }

        st += alpha * delta;
        if (st > clip) {
            st = clip;
        } else if (st < -clip) {
            st = -clip;
        }
        state[s] = st;
        total += st;
    }

    return total;
}
