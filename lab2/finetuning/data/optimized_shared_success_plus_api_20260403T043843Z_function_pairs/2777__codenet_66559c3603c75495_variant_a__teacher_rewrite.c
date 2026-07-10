/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2777
 * Dataset record id: teacher::codenet_66559c3603c75495_variant_a::grounded_direct_v1
 * sample_id: codenet_66559c3603c75495_variant_a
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
float update_stride_envelope(const float *input, float *envelope, int n, int stride, float rise, float fall, float gate) {
    float total = 0.0f;
    if (!input || !envelope || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    for (int i = 0; i < n; ++i) {
        float x = input[i * stride];
        float prev = envelope[i];
        float next;

        if (x > prev) {
            next = prev + (x - prev) * rise;
        } else {
            next = prev + (x - prev) * fall;
        }

        if (next < gate) {
            next = 0.0f;
        }

        envelope[i] = next;
        total += next;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float update_stride_envelope(const float *input, float *envelope, int n, int stride, float rise, float fall, float gate)
{
    if (!input || !envelope || n <= 0 || stride <= 0) {
        return 0.0f;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    const size_t nn = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e32m1(nn);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    const vfloat32m1_t vzero1 = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    size_t i = 0;
    for (; i + vlmax <= nn; i += vlmax) {
        vfloat32m1_t vx = __riscv_vlse32_v_f32m1(input + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vlmax);
        vfloat32m1_t vprev = __riscv_vle32_v_f32m1(envelope + i, vlmax);

        vfloat32m1_t vdiff = __riscv_vfadd_vv_f32m1(vx, __riscv_vfmul_vf_f32m1(vprev, -1.0f, vlmax), vlmax);
        vfloat32m1_t vnext_rise =
            __riscv_vfadd_vv_f32m1(vprev, __riscv_vfmul_vf_f32m1(vdiff, rise, vlmax), vlmax);
        vfloat32m1_t vnext_fall =
            __riscv_vfadd_vv_f32m1(vprev, __riscv_vfmul_vf_f32m1(vdiff, fall, vlmax), vlmax);

        vbool32_t mrise = __riscv_vmflt_vv_f32m1_b32(vprev, vx, vlmax);
        vfloat32m1_t vnext = __riscv_vmerge_vvm_f32m1(vnext_fall, vnext_rise, mrise, vlmax);

        vbool32_t mgate = __riscv_vmflt_vf_f32m1_b32(vnext, gate, vlmax);
        vnext = __riscv_vmerge_vvm_f32m1(vnext, vzero, mgate, vlmax);

        __riscv_vse32_v_f32m1(envelope + i, vnext, vlmax);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vnext, vlmax);
    }

    float total = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero1, vlmax));

    for (; i < nn; ++i) {
        float x = input[(ptrdiff_t)i * (ptrdiff_t)stride];
        float prev = envelope[i];
        float next;

        if (x > prev) {
            next = prev + (x - prev) * rise;
        } else {
            next = prev + (x - prev) * fall;
        }

        if (next < gate) {
            next = 0.0f;
        }

        envelope[i] = next;
        total += next;
    }

    return total;
}
