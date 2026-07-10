/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5157
 * Dataset record id: teacher::codenet_cbeda7e818bfb898_variant_a::grounded_direct_v1
 * sample_id: codenet_cbeda7e818bfb898_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
double masked_stride_accumulate(const float *input, float *state, int n, int stride, unsigned int steps, float base_gain) {
    if (input == 0 || state == 0 || n <= 0) {
        return 0.0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    double chosen_gain = 1.0;
    double tmp = (double)base_gain;

    while (steps) {
        if (steps & 1U) {
            int idx = 0;
            while (idx < n) {
                float src = *(input + idx);
                float cur = *(state + idx);
                float delta = src - cur;

                if (delta > 0.0f) {
                    cur += (float)(delta * tmp);
                } else {
                    cur += (float)(delta * (tmp * 0.5));
                }

                *(state + idx) = cur;
                idx += stride;
            }
            chosen_gain *= tmp;
        }

        tmp *= tmp;
        steps >>= 1;
    }

    double sum = 0.0;
    int idx = 0;
    while (idx < n) {
        sum += (double)*(state + idx);
        idx += stride;
    }

    return sum * chosen_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double masked_stride_accumulate(const float *input, float *state, int n, int stride, unsigned int steps, float base_gain)
{
    if (input == 0 || state == 0 || n <= 0) {
        return 0.0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    double chosen_gain = 1.0;
    double tmp = (double)base_gain;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    while (steps) {
        if (steps & 1U) {
            double gpos = tmp;
            double gneg = tmp * 0.5;
            size_t len = (size_t)n;
            size_t idx = 0;
            while (idx < len) {
                size_t remaining = (len - idx + (size_t)stride - 1) / (size_t)stride;
                size_t vl = __riscv_vsetvl_e32m1(remaining);

                const float *in_ptr = input + idx;
                float *st_ptr = state + idx;

                vfloat32m1_t vin = __riscv_vlse32_v_f32m1(in_ptr, byte_stride, vl);
                vfloat32m1_t vcur = __riscv_vlse32_v_f32m1(st_ptr, byte_stride, vl);
                vfloat32m1_t vdelta = __riscv_vfsub_vv_f32m1(vin, vcur, vl);

                vbool32_t mpos = __riscv_vmfgt_vf_f32m1_b32(vdelta, 0.0f, vl);
                vfloat64m2_t vdelta64 = __riscv_vfwcvt_f_f_v_f64m2(vdelta, vl);
                vfloat64m2_t vpos64 = __riscv_vfmul_vf_f64m2(vdelta64, gpos, vl);
                vfloat64m2_t vneg64 = __riscv_vfmul_vf_f64m2(vdelta64, gneg, vl);
                vfloat32m1_t vpos = __riscv_vfncvt_f_f_w_f32m1(vpos64, vl);
                vfloat32m1_t vneg = __riscv_vfncvt_f_f_w_f32m1(vneg64, vl);
                vfloat32m1_t vupd = __riscv_vmerge_vvm_f32m1(vneg, vpos, mpos, vl);

                vfloat32m1_t vnew = __riscv_vfadd_vv_f32m1(vcur, vupd, vl);
                __riscv_vsse32_v_f32m1(st_ptr, byte_stride, vnew, vl);

                idx += vl * (size_t)stride;
            }

            chosen_gain *= tmp;
        }

        tmp *= tmp;
        steps >>= 1;
    }

    size_t len = (size_t)n;
    size_t count = (len + (size_t)stride - 1) / (size_t)stride;
    size_t vlmax = __riscv_vsetvl_e32m1(count);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (size_t idx = 0; idx < len;) {
        size_t remaining = (len - idx + (size_t)stride - 1) / (size_t)stride;
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vfloat32m1_t v = __riscv_vlse32_v_f32m1(state + idx, byte_stride, vl);
        vfloat64m2_t v64 = __riscv_vfwcvt_f_f_v_f64m2(v, vl);
        vacc = __riscv_vfadd_vv_f64m2(vacc, v64, vl);
        idx += vl * (size_t)stride;
    }

    size_t vl = __riscv_vsetvl_e32m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m2_f64m1(vacc, vzero, vl);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vsum);
    return sum * chosen_gain;
}
