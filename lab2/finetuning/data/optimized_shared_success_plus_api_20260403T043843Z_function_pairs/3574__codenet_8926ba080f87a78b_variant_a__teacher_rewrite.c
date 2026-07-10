/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3574
 * Dataset record id: teacher::codenet_8926ba080f87a78b_variant_a::grounded_direct_v1
 * sample_id: codenet_8926ba080f87a78b_variant_a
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
double codenet_fission_variant_a(const double *x, int num_out, int dim, int stride, double *min_dist)
{
    if (x == 0 || min_dist == 0 || num_out <= 1 || dim <= 0 || stride < dim) {
        return 0.0;
    }

    double sum = 0.0;
    int used = 0;

    for (int i = 0; i < num_out; ++i) {
        const double *pi = x + i * stride;
        double best = 0.0;
        int found = 0;

        for (int j = 0; j < num_out; ++j) {
            if (j == i) {
                continue;
            }

            const double *pj = x + j * stride;
            double dist2 = 0.0;

            for (int k = 0; k < dim; ++k) {
                double diff = pi[k] - pj[k];
                dist2 += diff * diff;
            }

            if (!found || dist2 < best) {
                best = dist2;
                found = 1;
            }
        }

        if (found) {
            min_dist[i] = best;
            if (best > 0.0) {
                sum += best;
            }
            used += 1;
        } else {
            min_dist[i] = 0.0;
        }
    }

    return used > 0 ? sum / (double)used : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_fission_variant_a(const double *x, int num_out, int dim, int stride, double *min_dist)
{
    if (x == 0 || min_dist == 0 || num_out <= 1 || dim <= 0 || stride < dim) {
        return 0.0;
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)dim);
    double sum = 0.0;
    int used = 0;

    for (int i = 0; i < num_out; ++i) {
        const double *pi = x + (ptrdiff_t)i * stride;
        double best = 0.0;
        int found = 0;

        for (int j = 0; j < num_out; ++j) {
            if (j == i) {
                continue;
            }

            const double *pj = x + (ptrdiff_t)j * stride;
            double dist2 = 0.0;
            size_t k = 0;
            vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            while (k < (size_t)dim) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)dim - k);
                vfloat64m1_t vpi = __riscv_vle64_v_f64m1(pi + k, vl);
                vfloat64m1_t vpj = __riscv_vle64_v_f64m1(pj + k, vl);
                vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vpi, vpj, vl);
                vfloat64m1_t vprod = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
                vsum = __riscv_vfadd_vv_f64m1(vsum, vprod, vl);
                k += vl;
            }
            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
            dist2 = __riscv_vfmv_f_s_f64m1_f64(vred);

            if (!found || dist2 < best) {
                best = dist2;
                found = 1;
            }
        }

        if (found) {
            min_dist[i] = best;
            if (best > 0.0) {
                sum += best;
            }
            used += 1;
        } else {
            min_dist[i] = 0.0;
        }
    }

    return used > 0 ? sum / (double)used : 0.0;
}
