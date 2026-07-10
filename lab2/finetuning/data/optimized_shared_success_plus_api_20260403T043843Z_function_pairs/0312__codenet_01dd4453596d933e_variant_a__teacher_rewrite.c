/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0312
 * Dataset record id: teacher::codenet_01dd4453596d933e_variant_a::grounded_direct_v1
 * sample_id: codenet_01dd4453596d933e_variant_a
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
int train_neighborhood_codebook(
    const double *samples,
    int num_samples,
    int num_features,
    double *weights,
    int num_units,
    double alpha_start,
    double alpha_min,
    double alpha_step,
    int initial_radius,
    int sample_stride,
    int max_iters,
    double *loss_history)
{
    if (samples == 0 || weights == 0) {
        return 0;
    }
    if (num_samples <= 0 || num_features <= 0 || num_units <= 0 || max_iters <= 0) {
        return 0;
    }
    if (alpha_start <= alpha_min) {
        return 0;
    }
    if (alpha_step <= 0.0) {
        alpha_step = 0.001;
    }
    if (sample_stride <= 0) {
        sample_stride = 1;
    }

    int radius = initial_radius;
    if (radius < 0) {
        radius = 0;
    }

    double alpha = alpha_start;
    int iter = 0;

    for (iter = 0; iter < max_iters && alpha > alpha_min; ++iter, alpha -= alpha_step) {
        double total_loss = 0.0;
        int sample_base = (iter * sample_stride) % num_samples;

        for (int s = 0; s < num_samples; ++s) {
            int sample_idx = (sample_base + s * sample_stride) % num_samples;
            const double *x = samples + sample_idx * num_features;

            int best_unit = 0;
            double best_dist = 0.0;

            {
                const double *w0 = weights;
                for (int f = 0; f < num_features; ++f) {
                    double d = x[f] - w0[f];
                    best_dist += d * d;
                }
            }

            for (int u = 1; u < num_units; ++u) {
                const double *w = weights + u * num_features;
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double d = x[f] - w[f];
                    dist += d * d;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_unit = u;
                }
            }

            total_loss += best_dist;

            for (int u = 0; u < num_units; ++u) {
                int gap = u - best_unit;
                if (gap < 0) {
                    gap = -gap;
                }
                if (gap <= radius) {
                    double local_lr = alpha / (1.0 + (double)gap);
                    double *w = weights + u * num_features;
                    for (int f = 0; f < num_features; ++f) {
                        w[f] += (x[f] - w[f]) * local_lr;
                    }
                }
            }
        }

        if (loss_history != 0) {
            loss_history[iter] = total_loss / (double)num_samples;
        }

        if ((iter + 1) % 12 == 0 && radius > 0) {
            radius -= 1;
        }
    }

    return iter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int train_neighborhood_codebook(const double *samples, int num_samples, int num_features, double *weights, int num_units, double alpha_start, double alpha_min, double alpha_step, int initial_radius, int sample_stride, int max_iters, double *loss_history)
{
    if (samples == 0 || weights == 0) {
        return 0;
    }
    if (num_samples <= 0 || num_features <= 0 || num_units <= 0 || max_iters <= 0) {
        return 0;
    }
    if (alpha_start <= alpha_min) {
        return 0;
    }
    if (alpha_step <= 0.0) {
        alpha_step = 0.001;
    }
    if (sample_stride <= 0) {
        sample_stride = 1;
    }

    int radius = initial_radius;
    if (radius < 0) {
        radius = 0;
    }

    double alpha = alpha_start;
    int iter = 0;

    for (iter = 0; iter < max_iters && alpha > alpha_min; ++iter, alpha -= alpha_step) {
        double total_loss = 0.0;
        int sample_base = (iter * sample_stride) % num_samples;

        for (int s = 0; s < num_samples; ++s) {
            int sample_idx = (sample_base + s * sample_stride) % num_samples;
            const double *x = samples + sample_idx * num_features;

            int best_unit = 0;
            double best_dist = 0.0;

            {
                const double *w0 = weights;
                for (int f = 0; f < num_features; ++f) {
                    double d = x[f] - w0[f];
                    best_dist += d * d;
                }
            }

            for (int u = 1; u < num_units; ++u) {
                const double *w = weights + u * num_features;
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double d = x[f] - w[f];
                    dist += d * d;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_unit = u;
                }
            }

            total_loss += best_dist;

            for (int u = 0; u < num_units; ++u) {
                int gap = u - best_unit;
                if (gap < 0) {
                    gap = -gap;
                }
                if (gap <= radius) {
                    double local_lr = alpha / (1.0 + (double)gap);
                    double *w = weights + u * num_features;

                    int f = 0;
                    while (f < num_features) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(num_features - f));
                        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + f, vl);
                        vfloat64m1_t vw = __riscv_vle64_v_f64m1(w + f, vl);
                        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vw, vl);
                        vfloat64m1_t vnew = __riscv_vfmacc_vf_f64m1(vw, local_lr, vdiff, vl);
                        __riscv_vse64_v_f64m1(w + f, vnew, vl);
                        f += (int)vl;
                    }
                }
            }
        }

        if (loss_history != 0) {
            loss_history[iter] = total_loss / (double)num_samples;
        }

        if ((iter + 1) % 12 == 0 && radius > 0) {
            radius -= 1;
        }
    }

    return iter;
}
