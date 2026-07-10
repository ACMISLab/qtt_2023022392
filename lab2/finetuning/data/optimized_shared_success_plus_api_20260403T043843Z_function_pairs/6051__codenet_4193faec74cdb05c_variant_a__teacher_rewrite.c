/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6051
 * Dataset record id: teacher::codenet_4193faec74cdb05c_variant_a::whitelist_strict_v1
 * sample_id: codenet_4193faec74cdb05c_variant_a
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
double weighted_stride_reduce(const double *signal, const double *coeff, int count, int stride, double bias, double gate, double *out_value)
{
    double acc = bias;

    for (int i = 0; i < count; ++i) {
        double s = signal[i * stride];
        double t = s * coeff[i];

        if (s >= gate) {
            acc += t;
        } else if (s <= -gate) {
            acc -= 0.5 * t;
        } else {
            acc += 0.25 * t;
        }
    }

    if (out_value) {
        out_value[0] = acc;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double weighted_stride_reduce(const double *signal, const double *coeff, int count, int stride, double bias, double gate, double *out_value)
{
    if (count <= 0) {
        if (out_value) {
            out_value[0] = bias;
        }
        return bias;
    }

    const double neg_gate = -gate;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)count);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - i));

        vfloat64m1_t vs = (stride == 1) ? __riscv_vle64_v_f64m1(signal + i, vl)
                                        : __riscv_vlse64_v_f64m1(signal + (ptrdiff_t)i * (ptrdiff_t)stride,
                                                                 byte_stride, vl);
        vfloat64m1_t vc = __riscv_vle64_v_f64m1(coeff + i, vl);
        vfloat64m1_t vt = __riscv_vfmul_vv_f64m1(vs, vc, vl);

        vbool64_t m_ge = __riscv_vmfge_vf_f64m1_b64(vs, gate, vl);
        vbool64_t m_le_raw = __riscv_vmfle_vf_f64m1_b64(vs, neg_gate, vl);
        vbool64_t m_le = __riscv_vmand_mm_b64(m_le_raw, __riscv_vmnot_m_b64(m_ge, vl), vl);

        vfloat64m1_t vcontrib = __riscv_vfmul_vf_f64m1(vt, 0.25, vl);
        vfloat64m1_t vneg = __riscv_vfmul_vf_f64m1(vt, -0.5, vl);
        vcontrib = __riscv_vmerge_vvm_f64m1(vcontrib, vneg, m_le, vl);
        vcontrib = __riscv_vmerge_vvm_f64m1(vcontrib, vt, m_ge, vl);

        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vcontrib, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero1, vlmax);
    double acc = bias + __riscv_vfmv_f_s_f64m1_f64(vred);

    if (out_value) {
        out_value[0] = acc;
    }

    return acc;
}
