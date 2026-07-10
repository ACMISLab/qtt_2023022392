/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2774
 * Dataset record id: teacher::codenet_66536966a21337f4_variant_a::grounded_direct_v1
 * sample_id: codenet_66536966a21337f4_variant_a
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
void adaptive_weight_step(const double *x, const double *mask, double *weights, int length, int sample_stride, double target, double eta, double max_delta) {
    if (x == 0 || weights == 0 || length <= 0 || sample_stride <= 0) {
        return;
    }

    double prediction = weights[length];
    double energy = 1e-12;

    for (int i = 0; i < length; i += sample_stride) {
        prediction += weights[i] * x[i];
        energy += x[i] * x[i];
    }

    double error = target - prediction;
    double delta = eta * error / energy;

    if (delta > max_delta) {
        delta = max_delta;
    } else if (delta < -max_delta) {
        delta = -max_delta;
    }

    for (int i = 0; i < length; ++i) {
        double feature = x[i];
        if (mask != 0) {
            feature *= mask[i];
        }

        if (feature > 0.0 || feature < 0.0) {
            double old_w = weights[i];
            double shrink = 1.0 - eta * 0.0005;
            weights[i] = old_w * shrink + delta * feature;
        } else if ((i % 4) == 0) {
            weights[i] *= 0.999;
        }
    }

    if (error >= 0.0) {
        weights[length] += delta;
    } else {
        weights[length] += 0.5 * delta;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void adaptive_weight_step(const double *x, const double *mask, double *weights, int length, int sample_stride, double target, double eta, double max_delta)
{
    if (x == 0 || weights == 0 || length <= 0 || sample_stride <= 0) {
        return;
    }

    double prediction = weights[length];
    double energy = 1e-12;

    if (sample_stride == 1) {
        const size_t n = (size_t)length;
        const size_t vlmax = __riscv_vsetvl_e64m1(n);
        size_t i = 0;

        vfloat64m1_t vpred = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vener = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        for (; i + vlmax <= n; i += vlmax) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
            vfloat64m1_t vw = __riscv_vle64_v_f64m1(weights + i, vlmax);
            vpred = __riscv_vfmacc_vv_f64m1(vpred, vw, vx, vlmax);
            vener = __riscv_vfmacc_vv_f64m1(vener, vx, vx, vlmax);
        }

        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        prediction += __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vpred, vzero, vlmax));
        energy += __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vener, vzero, vlmax));

        for (; i < n; ++i) {
            double xv = x[i];
            prediction += weights[i] * xv;
            energy += xv * xv;
        }
    } else {
        for (int i = 0; i < length; i += sample_stride) {
            double xv = x[i];
            prediction += weights[i] * xv;
            energy += xv * xv;
        }
    }

    double error = target - prediction;
    double delta = eta * error / energy;

    if (delta > max_delta) {
        delta = max_delta;
    } else if (delta < -max_delta) {
        delta = -max_delta;
    }

    const double shrink = 1.0 - eta * 0.0005;

    size_t i = 0;
    if (mask != 0) {
        while (i < (size_t)length) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)length - i);

            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vm = __riscv_vle64_v_f64m1(mask + i, vl);
            vfloat64m1_t vfeat = __riscv_vfmul_vv_f64m1(vx, vm, vl);
            vfloat64m1_t vw = __riscv_vle64_v_f64m1(weights + i, vl);

            vbool64_t mgt = __riscv_vmfgt_vf_f64m1_b64(vfeat, 0.0, vl);
            vbool64_t mlt = __riscv_vmflt_vf_f64m1_b64(vfeat, 0.0, vl);
            vbool64_t mnz = __riscv_vmor_mm_b64(mgt, mlt, vl);

            vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            vuint64m1_t idx = __riscv_vadd_vx_u64m1(vid, (unsigned long)i, vl);
            vuint64m1_t mod = __riscv_vand_vx_u64m1(idx, 3, vl);
            vbool64_t mmod4 = __riscv_vmseq_vx_u64m1_b64(mod, 0, vl);
            vbool64_t mdecay = __riscv_vmand_mm_b64(mmod4, __riscv_vmnot_m_b64(mnz, vl), vl);

            vfloat64m1_t vnew = __riscv_vfmacc_vf_f64m1(__riscv_vfmul_vf_f64m1(vw, shrink, vl), delta, vfeat, vl);
            vfloat64m1_t vdecay = __riscv_vfmul_vf_f64m1(vw, 0.999, vl);

            __riscv_vse64_v_f64m1_m(mnz, weights + i, vnew, vl);
            __riscv_vse64_v_f64m1_m(mdecay, weights + i, vdecay, vl);
            i += vl;
        }
    } else {
        while (i < (size_t)length) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)length - i);

            vfloat64m1_t vfeat = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vw = __riscv_vle64_v_f64m1(weights + i, vl);

            vbool64_t mgt = __riscv_vmfgt_vf_f64m1_b64(vfeat, 0.0, vl);
            vbool64_t mlt = __riscv_vmflt_vf_f64m1_b64(vfeat, 0.0, vl);
            vbool64_t mnz = __riscv_vmor_mm_b64(mgt, mlt, vl);

            vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
            vuint64m1_t idx = __riscv_vadd_vx_u64m1(vid, (unsigned long)i, vl);
            vuint64m1_t mod = __riscv_vand_vx_u64m1(idx, 3, vl);
            vbool64_t mmod4 = __riscv_vmseq_vx_u64m1_b64(mod, 0, vl);
            vbool64_t mdecay = __riscv_vmand_mm_b64(mmod4, __riscv_vmnot_m_b64(mnz, vl), vl);

            vfloat64m1_t vnew = __riscv_vfmacc_vf_f64m1(__riscv_vfmul_vf_f64m1(vw, shrink, vl), delta, vfeat, vl);
            vfloat64m1_t vdecay = __riscv_vfmul_vf_f64m1(vw, 0.999, vl);

            __riscv_vse64_v_f64m1_m(mnz, weights + i, vnew, vl);
            __riscv_vse64_v_f64m1_m(mdecay, weights + i, vdecay, vl);
            i += vl;
        }
    }

    if (error >= 0.0) {
        weights[length] += delta;
    } else {
        weights[length] += 0.5 * delta;
    }
}
