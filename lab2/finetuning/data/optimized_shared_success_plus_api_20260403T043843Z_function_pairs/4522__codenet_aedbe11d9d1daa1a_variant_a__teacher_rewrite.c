/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4522
 * Dataset record id: teacher::codenet_aedbe11d9d1daa1a_variant_a::grounded_direct_v1
 * sample_id: codenet_aedbe11d9d1daa1a_variant_a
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
int refine_linear_separator(const double *samples, const int *labels, int n, int dim, int stride, double *weights, double *bias, double lr, double reg) {
    if (!samples || !labels || !weights || !bias || n <= 0 || dim <= 0 || stride < dim || lr <= 0.0) {
        return 0;
    }

    if (reg < 0.0) {
        reg = 0.0;
    }

    double shrink = 1.0 - lr * reg;
    if (shrink < 0.0) {
        shrink = 0.0;
    }

    int updates = 0;

    for (int i = 0; i < n; ++i) {
        const double *row = samples + i * stride;
        int yi = (labels[i] > 0) ? 1 : -1;

        double score = *bias;
        for (int j = 0; j < dim; ++j) {
            score += weights[j] * row[j];
        }

        if ((double)yi * score < 1.0) {
            for (int j = 0; j < dim; ++j) {
                weights[j] = weights[j] * shrink + lr * (double)yi * row[j];
            }
            *bias += lr * (double)yi;
            ++updates;
        } else {
            for (int j = 0; j < dim; ++j) {
                weights[j] *= shrink;
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int refine_linear_separator(const double *samples, const int *labels, int n, int dim, int stride, double *weights, double *bias, double lr, double reg)
{
    if (!samples || !labels || !weights || !bias || n <= 0 || dim <= 0 || stride < dim || lr <= 0.0) {
        return 0;
    }

    if (reg < 0.0) {
        reg = 0.0;
    }

    double shrink = 1.0 - lr * reg;
    if (shrink < 0.0) {
        shrink = 0.0;
    }

    int updates = 0;

    for (int i = 0; i < n; ++i) {
        const double *row = samples + (ptrdiff_t)i * (ptrdiff_t)stride;
        int yi = (labels[i] > 0) ? 1 : -1;

        size_t vl = __riscv_vsetvl_e64m1((size_t)dim);
        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vacc = vzero;

        for (int j = 0; j < dim; j += (int)vl) {
            size_t remaining = (size_t)dim - (size_t)j;
            vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vl);

            vfloat64m1_t vw = __riscv_vle64_v_f64m1_m(m, weights + j, vl);
            vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, row + j, vl);

            vfloat64m1_t vprod = __riscv_vfmul_vv_f64m1(vw, vx, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vprod, vl);
        }

        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        double score = *bias + __riscv_vfmv_f_s_f64m1_f64(vred);

        if ((double)yi * score < 1.0) {
            double step = lr * (double)yi;
            for (int j = 0; j < dim; ) {
                size_t vl2 = __riscv_vsetvl_e64m1((size_t)(dim - j));
                vfloat64m1_t vw = __riscv_vle64_v_f64m1(weights + j, vl2);
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(row + j, vl2);
                vw = __riscv_vfmul_vf_f64m1(vw, shrink, vl2);
                vx = __riscv_vfmul_vf_f64m1(vx, step, vl2);
                vw = __riscv_vfadd_vv_f64m1(vw, vx, vl2);
                __riscv_vse64_v_f64m1(weights + j, vw, vl2);
                j += (int)vl2;
            }

            *bias += lr * (double)yi;
            ++updates;
        } else {
            for (int j = 0; j < dim; ) {
                size_t vl2 = __riscv_vsetvl_e64m1((size_t)(dim - j));
                vfloat64m1_t vw = __riscv_vle64_v_f64m1(weights + j, vl2);
                vw = __riscv_vfmul_vf_f64m1(vw, shrink, vl2);
                __riscv_vse64_v_f64m1(weights + j, vw, vl2);
                j += (int)vl2;
            }
        }
    }

    return updates;
}
