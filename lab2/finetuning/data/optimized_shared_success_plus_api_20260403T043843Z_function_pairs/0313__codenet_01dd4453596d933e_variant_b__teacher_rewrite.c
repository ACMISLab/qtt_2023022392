/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0313
 * Dataset record id: teacher::codenet_01dd4453596d933e_variant_b::grounded_direct_v1
 * sample_id: codenet_01dd4453596d933e_variant_b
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
void train_grid_codebook(const double *samples, int num_samples, int num_features,
                         double *weights, int grid_rows, int grid_cols,
                         double alpha_start, double alpha_min, double alpha_decay,
                         int radius_start)
{
    if (!samples || !weights || num_samples <= 0 || num_features <= 0 ||
        grid_rows <= 0 || grid_cols <= 0 || alpha_decay <= 0.0 ||
        alpha_start <= alpha_min) {
        return;
    }

    int units = grid_rows * grid_cols;
    int radius = radius_start > 0 ? radius_start : 1;
    double alpha = alpha_start;
    int iter = 0;

    for (; alpha > alpha_min; alpha -= alpha_decay, ++iter) {
        for (int s = 0; s < num_samples; ++s) {
            const double *x = samples + s * num_features;

            int bmu = 0;
            double best_dist = 0.0;
            const double *w0 = weights;
            for (int f = 0; f < num_features; ++f) {
                double diff = x[f] - w0[f];
                best_dist += diff * diff;
            }

            for (int u = 1; u < units; ++u) {
                const double *wu = weights + u * num_features;
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double diff = x[f] - wu[f];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    bmu = u;
                }
            }

            int center_r = bmu / grid_cols;
            int center_c = bmu - center_r * grid_cols;
            int r0 = center_r - radius;
            int r1 = center_r + radius;
            int c0 = center_c - radius;
            int c1 = center_c + radius;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= grid_rows) r1 = grid_rows - 1;
            if (c1 >= grid_cols) c1 = grid_cols - 1;

            int radius2 = radius * radius;
            for (int r = r0; r <= r1; ++r) {
                int dr = r - center_r;
                for (int c = c0; c <= c1; ++c) {
                    int dc = c - center_c;
                    int d2 = dr * dr + dc * dc;
                    if (d2 > radius2) {
                        continue;
                    }

                    double influence = (double)(radius2 - d2 + 1) / (double)(radius2 + 1);
                    double local_lr = alpha * influence;
                    double *wc = weights + (r * grid_cols + c) * num_features;

                    int f = 0;
                    for (; f + 3 < num_features; f += 4) {
                        wc[f]     += local_lr * (x[f]     - wc[f]);
                        wc[f + 1] += local_lr * (x[f + 1] - wc[f + 1]);
                        wc[f + 2] += local_lr * (x[f + 2] - wc[f + 2]);
                        wc[f + 3] += local_lr * (x[f + 3] - wc[f + 3]);
                    }
                    for (; f < num_features; ++f) {
                        wc[f] += local_lr * (x[f] - wc[f]);
                    }
                }
            }
        }

        if ((iter + 1) % 8 == 0 && radius > 1) {
            --radius;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void train_grid_codebook(const double *samples, int num_samples, int num_features, double *weights, int grid_rows, int grid_cols, double alpha_start, double alpha_min, double alpha_decay, int radius_start)
{
    if (!samples || !weights || num_samples <= 0 || num_features <= 0 ||
        grid_rows <= 0 || grid_cols <= 0 || alpha_decay <= 0.0 ||
        alpha_start <= alpha_min) {
        return;
    }

    int units = grid_rows * grid_cols;
    int radius = radius_start > 0 ? radius_start : 1;
    double alpha = alpha_start;
    int iter = 0;

    for (; alpha > alpha_min; alpha -= alpha_decay, ++iter) {
        for (int s = 0; s < num_samples; ++s) {
            const double *x = samples + (size_t)s * (size_t)num_features;

            int bmu = 0;
            double best_dist = 0.0;
            const double *w0 = weights;
            for (int f = 0; f < num_features; ++f) {
                double diff = x[f] - w0[f];
                best_dist += diff * diff;
            }

            for (int u = 1; u < units; ++u) {
                const double *wu = weights + (size_t)u * (size_t)num_features;
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double diff = x[f] - wu[f];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    bmu = u;
                }
            }

            int center_r = bmu / grid_cols;
            int center_c = bmu - center_r * grid_cols;
            int r0 = center_r - radius;
            int r1 = center_r + radius;
            int c0 = center_c - radius;
            int c1 = center_c + radius;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= grid_rows) r1 = grid_rows - 1;
            if (c1 >= grid_cols) c1 = grid_cols - 1;

            int radius2 = radius * radius;
            for (int r = r0; r <= r1; ++r) {
                int dr = r - center_r;
                for (int c = c0; c <= c1; ++c) {
                    int dc = c - center_c;
                    int d2 = dr * dr + dc * dc;
                    if (d2 > radius2) {
                        continue;
                    }

                    double influence = (double)(radius2 - d2 + 1) / (double)(radius2 + 1);
                    double local_lr = alpha * influence;
                    double *wc = weights + (size_t)(r * grid_cols + c) * (size_t)num_features;

                    int f = 0;
                    while (f < num_features) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(num_features - f));
                        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + f, vl);
                        vfloat64m1_t vw = __riscv_vle64_v_f64m1(wc + f, vl);
                        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vw, vl);
                        vfloat64m1_t vout = __riscv_vfmacc_vf_f64m1(vw, local_lr, vdiff, vl);
                        __riscv_vse64_v_f64m1(wc + f, vout, vl);
                        f += (int)vl;
                    }
                }
            }
        }

        if ((iter + 1) % 8 == 0 && radius > 1) {
            --radius;
        }
    }
}
