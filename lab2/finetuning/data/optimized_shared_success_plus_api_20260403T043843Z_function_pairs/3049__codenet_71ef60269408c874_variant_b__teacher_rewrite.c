/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3049
 * Dataset record id: teacher::codenet_71ef60269408c874_variant_b::grounded_direct_v1
 * sample_id: codenet_71ef60269408c874_variant_b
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
void train_som_grid_decay(const double *samples,
                          double *weights,
                          int num_samples,
                          int grid_rows,
                          int grid_cols,
                          int num_features,
                          double alpha_start,
                          double alpha_min,
                          int radius_start,
                          int max_iters)
{
    if (!samples || !weights || num_samples <= 0 || grid_rows <= 0 || grid_cols <= 0 ||
        num_features <= 0 || max_iters <= 0) {
        return;
    }

    double alpha = alpha_start;
    int radius = radius_start < 0 ? 0 : radius_start;
    int num_nodes = grid_rows * grid_cols;
    int iter = 0;

    for (; alpha > alpha_min && iter < max_iters; alpha -= 0.01, ++iter) {
        for (int sample_idx = 0; sample_idx < num_samples; ++sample_idx) {
            const double *x = samples + sample_idx * num_features;

            int best_node = 0;
            double best_dist = 0.0;
            for (int f = 0; f < num_features; ++f) {
                double d = x[f] - weights[f];
                best_dist += d * d;
            }

            for (int node = 1; node < num_nodes; ++node) {
                const double *w = weights + node * num_features;
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double d = x[f] - w[f];
                    dist += d * d;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_node = node;
                }
            }

            int br = best_node / grid_cols;
            int bc = best_node % grid_cols;

            int r0 = br - radius;
            int r1 = br + radius;
            int c0 = bc - radius;
            int c1 = bc + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= grid_rows) r1 = grid_rows - 1;
            if (c1 >= grid_cols) c1 = grid_cols - 1;

            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    int dr = r - br;
                    int dc = c - bc;
                    if (dr < 0) dr = -dr;
                    if (dc < 0) dc = -dc;

                    int manhattan = dr + dc;
                    if (manhattan > radius) {
                        continue;
                    }

                    double influence = (radius > 0)
                        ? (double)(radius - manhattan + 1) / (double)(radius + 1)
                        : 1.0;
                    double local_alpha = alpha * influence;

                    double *w = weights + (r * grid_cols + c) * num_features;
                    for (int f = 0; f < num_features; ++f) {
                        w[f] += local_alpha * (x[f] - w[f]);
                    }
                }
            }
        }

        if ((iter + 1) % 10 == 0 && radius > 0) {
            --radius;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void train_som_grid_decay(const double *samples, double *weights, int num_samples, int grid_rows,
                          int grid_cols, int num_features, double alpha_start, double alpha_min,
                          int radius_start, int max_iters)
{
    if (!samples || !weights || num_samples <= 0 || grid_rows <= 0 || grid_cols <= 0 ||
        num_features <= 0 || max_iters <= 0) {
        return;
    }

    double alpha = alpha_start;
    int radius = radius_start < 0 ? 0 : radius_start;
    int num_nodes = grid_rows * grid_cols;
    int iter = 0;

    for (; alpha > alpha_min && iter < max_iters; alpha -= 0.01, ++iter) {
        for (int sample_idx = 0; sample_idx < num_samples; ++sample_idx) {
            const double *x = samples + (size_t)sample_idx * (size_t)num_features;

            int best_node = 0;
            double best_dist = 0.0;
            for (int f = 0; f < num_features; ++f) {
                double d = x[f] - weights[f];
                best_dist += d * d;
            }

            for (int node = 1; node < num_nodes; ++node) {
                const double *w_node = weights + (size_t)node * (size_t)num_features;
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double d = x[f] - w_node[f];
                    dist += d * d;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_node = node;
                }
            }

            int br = best_node / grid_cols;
            int bc = best_node % grid_cols;

            int r0 = br - radius;
            int r1 = br + radius;
            int c0 = bc - radius;
            int c1 = bc + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= grid_rows) r1 = grid_rows - 1;
            if (c1 >= grid_cols) c1 = grid_cols - 1;

            for (int r = r0; r <= r1; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    int dr = r - br;
                    int dc = c - bc;
                    if (dr < 0) dr = -dr;
                    if (dc < 0) dc = -dc;

                    int manhattan = dr + dc;
                    if (manhattan > radius) {
                        continue;
                    }

                    double influence = (radius > 0)
                                           ? (double)(radius - manhattan + 1) / (double)(radius + 1)
                                           : 1.0;
                    double local_alpha = alpha * influence;

                    double *w = weights +
                                (size_t)(r * grid_cols + c) * (size_t)num_features;

                    for (int f = 0; f < num_features;) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(num_features - f));
                        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + f, vl);
                        vfloat64m1_t vw = __riscv_vle64_v_f64m1(w + f, vl);
                        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vw, vl);
                        vfloat64m1_t vscaled = __riscv_vfmul_vf_f64m1(vdiff, local_alpha, vl);
                        vfloat64m1_t vnew = __riscv_vfadd_vv_f64m1(vw, vscaled, vl);
                        __riscv_vse64_v_f64m1(w + f, vnew, vl);
                        f += (int)vl;
                    }
                }
            }
        }

        if ((iter + 1) % 10 == 0 && radius > 0) {
            --radius;
        }
    }
}
