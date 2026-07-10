/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2291
 * Dataset record id: teacher::codenet_52d8e3563eac442e_variant_a::grounded_direct_v1
 * sample_id: codenet_52d8e3563eac442e_variant_a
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
float train_stride_margin_step(const float *input, const float *target, float *weights, int n, int stride, float lr, float decay)
{
    if (n <= 0 || stride <= 0) return 0.0f;

    float loss_sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        int idx = i * stride;
        float x = input[idx];
        float w = weights[i];
        if (w == 0.0f) w = 1.0f;

        float err = x * w - target[i];
        float grad = err * x;

        if (grad > 0.75f) {
            grad = 0.75f;
        } else if (grad < -0.75f) {
            grad = -0.75f;
        }

        w -= lr * grad;
        if (err > 0.0f) {
            w *= (1.0f - decay);
        } else {
            w += decay * (1.0f - w);
        }

        weights[i] = w;
        loss_sum += (err >= 0.0f) ? err : -err;
    }

    return loss_sum / (float)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float train_stride_margin_step(const float *input, const float *target, float *weights, int n, int stride, float lr, float decay)
{
    if (n <= 0 || stride <= 0) return 0.0f;

    const long input_stride_bytes = (long)stride * (long)sizeof(float);
    const float one_minus_decay = 1.0f - decay;

    unsigned long vlmax = __riscv_vsetvl_e32m1((unsigned long)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int i = 0; i < n; ) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n - i));

        const float *in_ptr = input + (long)i * (long)stride;
        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(in_ptr, input_stride_bytes, vl);
        vfloat32m1_t vt = __riscv_vle32_v_f32m1(target + i, vl);
        vfloat32m1_t vw = __riscv_vle32_v_f32m1(weights + i, vl);

        vbool32_t m_w_zero = __riscv_vmfeq_vf_f32m1_b32(vw, 0.0f, vl);
        vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
        vw = __riscv_vmerge_vvm_f32m1(vw, vone, m_w_zero, vl);

        vfloat32m1_t verr = __riscv_vfsub_vv_f32m1(__riscv_vfmul_vv_f32m1(vx, vw, vl), vt, vl);
        vfloat32m1_t vgrad = __riscv_vfmul_vv_f32m1(verr, vx, vl);

        vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(vgrad, 0.75f, vl);
        vfloat32m1_t vgrad_hi = __riscv_vfmv_v_f_f32m1(0.75f, vl);
        vgrad = __riscv_vmerge_vvm_f32m1(vgrad, vgrad_hi, m_gt, vl);

        vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vgrad, -0.75f, vl);
        vfloat32m1_t vgrad_lo = __riscv_vfmv_v_f_f32m1(-0.75f, vl);
        vgrad = __riscv_vmerge_vvm_f32m1(vgrad, vgrad_lo, m_lt, vl);

        vfloat32m1_t vwn = __riscv_vfsub_vv_f32m1(vw, __riscv_vfmul_vf_f32m1(vgrad, lr, vl), vl);
        vfloat32m1_t vwmul = __riscv_vfmul_vf_f32m1(vwn, one_minus_decay, vl);
        vfloat32m1_t vwadd = __riscv_vfadd_vf_f32m1(vwmul, decay, vl);

        vbool32_t m_err_pos = __riscv_vmfgt_vf_f32m1_b32(verr, 0.0f, vl);
        vfloat32m1_t vwout = __riscv_vmerge_vvm_f32m1(vwadd, vwmul, m_err_pos, vl);
        __riscv_vse32_v_f32m1(weights + i, vwout, vl);

        vfloat32m1_t vnegerr = __riscv_vfneg_v_f32m1(verr, vl);
        vbool32_t m_err_ge = __riscv_vmfge_vf_f32m1_b32(verr, 0.0f, vl);
        vfloat32m1_t vabs = __riscv_vmerge_vvm_f32m1(vnegerr, verr, m_err_ge, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vabs, vl);

        i += (int)vl;
    }

    unsigned long vlred = __riscv_vsetvl_e32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlred);
    vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlred);
    float loss_sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    return loss_sum / (float)n;
}
