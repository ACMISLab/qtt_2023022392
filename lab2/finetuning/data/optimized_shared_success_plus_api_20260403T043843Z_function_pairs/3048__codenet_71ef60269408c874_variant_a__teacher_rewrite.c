/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3048
 * Dataset record id: teacher::codenet_71ef60269408c874_variant_a::grounded_direct_v1
 * sample_id: codenet_71ef60269408c874_variant_a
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
int train_codebook_scalar(const double *samples,
                          int num_samples,
                          int num_features,
                          double *weights,
                          int num_units,
                          double alpha_start,
                          double alpha_min,
                          double alpha_step,
                          int radius_start,
                          int radius_shrink_period)
{
    if (samples == 0 || weights == 0 || num_samples <= 0 || num_features <= 0 || num_units <= 0) {
        return 0;
    }
    if (alpha_start <= alpha_min || alpha_step <= 0.0) {
        return 0;
    }

    double alpha = alpha_start;
    int radius = radius_start > 0 ? radius_start : 0;
    int iter = 0;

    while (alpha > alpha_min) {
        for (int sample = 0; sample < num_samples; ++sample) {
            const double *x = samples + sample * num_features;

            int winner = 0;
            double best_dist = 0.0;

            for (int f = 0; f < num_features; ++f) {
                double d = x[f] - weights[f];
                best_dist += d * d;
            }

            for (int u = 1; u < num_units; ++u) {
                const double *wu = weights + u * num_features;
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double d = x[f] - wu[f];
                    dist += d * d;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    winner = u;
                }
            }

            int left = winner - radius;
            int right = winner + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= num_units) {
                right = num_units - 1;
            }

            for (int u = left; u <= right; ++u) {
                int gap = u - winner;
                if (gap < 0) {
                    gap = -gap;
                }

                double influence = 1.0 / (1.0 + (double)gap);
                double local_lr = alpha * influence;
                double *wu = weights + u * num_features;

                for (int f = 0; f < num_features; ++f) {
                    double delta = x[f] - wu[f];
                    if (delta > 0.0) {
                        wu[f] += local_lr * delta;
                    } else if (delta < 0.0) {
                        wu[f] += (local_lr * 0.75) * delta;
                    }
                }
            }
        }

        ++iter;
        if (radius_shrink_period > 0 && (iter % radius_shrink_period) == 0 && radius > 0) {
            --radius;
        }
        alpha -= alpha_step;
    }

    return iter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int train_codebook_scalar(const double *samples,
                          int num_samples,
                          int num_features,
                          double *weights,
                          int num_units,
                          double alpha_start,
                          double alpha_min,
                          double alpha_step,
                          int radius_start,
                          int radius_shrink_period)
{
    if (samples == 0 || weights == 0 || num_samples <= 0 || num_features <= 0 || num_units <= 0) {
        return 0;
    }
    if (alpha_start <= alpha_min || alpha_step <= 0.0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)num_features);
    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);

    double alpha = alpha_start;
    int radius = radius_start > 0 ? radius_start : 0;
    int iter = 0;

    while (alpha > alpha_min) {
        for (int sample = 0; sample < num_samples; ++sample) {
            const double *x = samples + (ptrdiff_t)sample * (ptrdiff_t)num_features;

            int winner = 0;
            double best_dist;

            {
                const double *wu = weights;
                vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
                for (int f = 0; f < num_features; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(num_features - f));
                    vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + f, vl);
                    vfloat64m1_t vw = __riscv_vle64_v_f64m1(wu + f, vl);
                    vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vw, vl);
                    vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
                    vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
                    f += (int)vl;
                }

                vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero1, vlmax);
                double dist = 0.0;
                __riscv_vse64_v_f64m1(&dist, vred, 1);
                best_dist = dist;
            }

            for (int u = 1; u < num_units; ++u) {
                const double *wu = weights + (ptrdiff_t)u * (ptrdiff_t)num_features;

                vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
                for (int f = 0; f < num_features; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(num_features - f));
                    vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + f, vl);
                    vfloat64m1_t vw = __riscv_vle64_v_f64m1(wu + f, vl);
                    vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vw, vl);
                    vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
                    vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
                    f += (int)vl;
                }

                vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero1, vlmax);
                double dist = 0.0;
                __riscv_vse64_v_f64m1(&dist, vred, 1);

                if (dist < best_dist) {
                    best_dist = dist;
                    winner = u;
                }
            }

            int left = winner - radius;
            int right = winner + radius;
            if (left < 0) {
                left = 0;
            }
            if (right >= num_units) {
                right = num_units - 1;
            }

            for (int u = left; u <= right; ++u) {
                int gap = u - winner;
                if (gap < 0) {
                    gap = -gap;
                }

                double influence = 1.0 / (1.0 + (double)gap);
                double local_lr = alpha * influence;
                double local_lr_neg = local_lr * 0.75;
                double *wu = weights + (ptrdiff_t)u * (ptrdiff_t)num_features;

                for (int f = 0; f < num_features; ) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(num_features - f));
                    vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + f, vl);
                    vfloat64m1_t vw = __riscv_vle64_v_f64m1(wu + f, vl);

                    vfloat64m1_t vdelta = __riscv_vfsub_vv_f64m1(vx, vw, vl);
                    vbool64_t mpos = __riscv_vmfgt_vf_f64m1_b64(vdelta, 0.0, vl);
                    vbool64_t mneg = __riscv_vmflt_vf_f64m1_b64(vdelta, 0.0, vl);

                    vfloat64m1_t vup_pos = __riscv_vfmul_vf_f64m1(vdelta, local_lr, vl);
                    vfloat64m1_t vup_neg = __riscv_vfmul_vf_f64m1(vdelta, local_lr_neg, vl);

                    vw = __riscv_vfadd_vv_f64m1_m(mpos, vw, vup_pos, vl);
                    vw = __riscv_vfadd_vv_f64m1_m(mneg, vw, vup_neg, vl);

                    __riscv_vse64_v_f64m1(wu + f, vw, vl);
                    f += (int)vl;
                }
            }
        }

        ++iter;
        if (radius_shrink_period > 0 && (iter % radius_shrink_period) == 0 && radius > 0) {
            --radius;
        }
        alpha -= alpha_step;
    }

    return iter;
}
