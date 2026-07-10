/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3170
 * Dataset record id: teacher::codenet_785646a5861fba08_variant_a::grounded_direct_v1
 * sample_id: codenet_785646a5861fba08_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
double bounded_transform_reduce(double *out, const double *in, int length, int stride, double a, double b) {
    if (!out || !in || length <= 0 || stride <= 0) {
        return 0.0;
    }

    if (a > b) {
        double t = a;
        a = b;
        b = t;
    }

    double sum = 0.0;
    for (int i = 0; i < length; ++i) {
        int idx = i * stride;
        double x = in[idx] * (1.0 + 0.05 * (double)(i % 11)) - 0.01 * (double)(i * i);

        if (x < a) {
            x = a + 0.25 * (a - x);
        } else if (x > b) {
            x = b - 0.25 * (x - b);
        }

        out[idx] = x;
        sum += x;
    }

    double mean = sum / (double)length;
    double score = 0.0;
    for (int i = 0; i < length; ++i) {
        int idx = i * stride;
        double d = out[idx] - mean;
        if (d < 0.0) {
            d = -d;
        }
        score += d;
    }

    return mean + score / (double)length;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double bounded_transform_reduce(double *out, const double *in, int length, int stride, double a, double b)
{
    if (!out || !in || length <= 0 || stride <= 0) {
        return 0.0;
    }

    if (a > b) {
        double t = a;
        a = b;
        b = t;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
    double coeff[length];
    double bias[length];

    for (int i = 0; i < length; ++i) {
        coeff[i] = 1.0 + 0.05 * (double)(i % 11);
        bias[i] = 0.01 * (double)(i * i);
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)length);
    vfloat64m1_t vsum_acc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(length - i));

        vfloat64m1_t vin = __riscv_vlse64_v_f64m1(in + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vfloat64m1_t vcoeff = __riscv_vle64_v_f64m1(coeff + i, vl);
        vfloat64m1_t vbias = __riscv_vle64_v_f64m1(bias + i, vl);

        vfloat64m1_t vx0 = __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(vin, vcoeff, vl), vbias, vl);

        vbool64_t mlt = __riscv_vmflt_vf_f64m1_b64(vx0, a, vl);
        vbool64_t mgt = __riscv_vmfgt_vf_f64m1_b64(vx0, b, vl);

        vfloat64m1_t vlow = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vx0, -0.25, vl), 1.25 * a, vl);
        vfloat64m1_t vhigh = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vx0, -0.25, vl), 1.25 * b, vl);

        vfloat64m1_t vx = __riscv_vmerge_vvm_f64m1(vx0, vlow, mlt, vl);
        vx = __riscv_vmerge_vvm_f64m1(vx, vhigh, mgt, vl);

        __riscv_vsse64_v_f64m1(out + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vx, vl);
        vsum_acc = __riscv_vfadd_vv_f64m1(vsum_acc, vx, vl);

        i += (int)vl;
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vsum_red = __riscv_vfredosum_vs_f64m1_f64m1(vsum_acc, vinit, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vsum_red);

    double mean = sum / (double)length;

    vfloat64m1_t vscore_acc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(length - i));

        vfloat64m1_t vout = __riscv_vlse64_v_f64m1(out + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vout, mean, vl);

        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vd, vl);
        vscore_acc = __riscv_vfadd_vv_f64m1(vscore_acc, vabs, vl);

        i += (int)vl;
    }

    vfloat64m1_t vscore_red = __riscv_vfredosum_vs_f64m1_f64m1(vscore_acc, vinit, vlmax);
    double score = __riscv_vfmv_f_s_f64m1_f64(vscore_red);

    return mean + score / (double)length;
}
