/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6433
 * Dataset record id: teacher::codenet_87810083610851fc_variant_b::minimal_main_loop_v1
 * sample_id: codenet_87810083610851fc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
float update_som_grid_epoch(const float *X, int num_samples, int num_features,
                            float *W, int rows, int cols,
                            float alpha, int radius, int block_cols)
{
    if (!X || !W || num_samples <= 0 || num_features <= 0 || rows <= 0 || cols <= 0) {
        return 0.0f;
    }

    if (radius < 0) {
        radius = 0;
    }
    if (block_cols <= 0 || block_cols > cols) {
        block_cols = cols;
    }

    int radius_sq = radius * radius;
    float total_best_dist = 0.0f;

    for (int sample = 0; sample < num_samples; ++sample) {
        const float *x = X + sample * num_features;
        float best_dist = 0.0f;
        int best_r = 0;
        int best_c = 0;
        int has_best = 0;

        for (int r = 0; r < rows; ++r) {
            for (int cb = 0; cb < cols; cb += block_cols) {
                int c_end = cb + block_cols;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int c = cb; c < c_end; ++c) {
                    int node = r * cols + c;
                    const float *w = W + node * num_features;
                    float dist = 0.0f;

                    for (int f = 0; f < num_features; ++f) {
                        float diff = x[f] - w[f];
                        dist += diff * diff;
                    }

                    if (!has_best || dist < best_dist) {
                        best_dist = dist;
                        best_r = r;
                        best_c = c;
                        has_best = 1;
                    }
                }
            }
        }

        total_best_dist += best_dist;

        int r0 = best_r - radius;
        int r1 = best_r + radius;
        int c0 = best_c - radius;
        int c1 = best_c + radius;

        if (r0 < 0) r0 = 0;
        if (c0 < 0) c0 = 0;
        if (r1 >= rows) r1 = rows - 1;
        if (c1 >= cols) c1 = cols - 1;

        for (int r = r0; r <= r1; ++r) {
            int dr = r - best_r;
            for (int c = c0; c <= c1; ++c) {
                int dc = c - best_c;
                int d2 = dr * dr + dc * dc;
                if (d2 > radius_sq) {
                    continue;
                }

                float influence = (radius_sq == 0)
                    ? 1.0f
                    : (float)(radius_sq - d2 + 1) / (float)(radius_sq + 1);

                int node = r * cols + c;
                float *w = W + node * num_features;
                for (int f = 0; f < num_features; ++f) {
                    w[f] += alpha * influence * (x[f] - w[f]);
                }
            }
        }
    }

    return total_best_dist / (float)num_samples;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float update_som_grid_epoch(const float *X, int num_samples, int num_features, float *W, int rows, int cols, float alpha, int radius, int block_cols)
{
    if (!X || !W || num_samples <= 0 || num_features <= 0 || rows <= 0 || cols <= 0) {
        return 0.0f;
    }

    if (radius < 0) {
        radius = 0;
    }
    if (block_cols <= 0 || block_cols > cols) {
        block_cols = cols;
    }

    int radius_sq = radius * radius;
    float total_best_dist = 0.0f;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)num_features);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int sample = 0; sample < num_samples; ++sample) {
        const float *x = X + (size_t)sample * (size_t)num_features;
        float best_dist = 0.0f;
        int best_r = 0;
        int best_c = 0;
        int has_best = 0;

        for (int r = 0; r < rows; ++r) {
            for (int cb = 0; cb < cols; cb += block_cols) {
                int c_end = cb + block_cols;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int c = cb; c < c_end; ++c) {
                    int node = r * cols + c;
                    const float *w = W + (size_t)node * (size_t)num_features;
                    vfloat32m1_t vsum = vzero;
                    int f = 0;
                    while (f < num_features) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(num_features - f));
                        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + f, vl);
                        vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + f, vl);
                        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vw, vl);
                        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                        vsum = __riscv_vfadd_vv_f32m1(vsum, vsq, vl);
                        f += (int)vl;
                    }
                    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
                    float dist = __riscv_vfmv_f_s_f32m1_f32(vred);

                    if (!has_best || dist < best_dist) {
                        best_dist = dist;
                        best_r = r;
                        best_c = c;
                        has_best = 1;
                    }
                }
            }
        }

        total_best_dist += best_dist;

        int r0 = best_r - radius;
        int r1 = best_r + radius;
        int c0 = best_c - radius;
        int c1 = best_c + radius;

        if (r0 < 0) r0 = 0;
        if (c0 < 0) c0 = 0;
        if (r1 >= rows) r1 = rows - 1;
        if (c1 >= cols) c1 = cols - 1;

        for (int r = r0; r <= r1; ++r) {
            int dr = r - best_r;
            for (int c = c0; c <= c1; ++c) {
                int dc = c - best_c;
                int d2 = dr * dr + dc * dc;
                if (d2 > radius_sq) {
                    continue;
                }

                float influence = (radius_sq == 0)
                    ? 1.0f
                    : (float)(radius_sq - d2 + 1) / (float)(radius_sq + 1);
                float scale = alpha * influence;

                int node = r * cols + c;
                float *w = W + (size_t)node * (size_t)num_features;

                int f = 0;
                while (f < num_features) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(num_features - f));
                    vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + f, vl);
                    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + f, vl);
                    vfloat32m1_t vtmp = __riscv_vfmacc_vf_f32m1(vw, scale, vx, vl);
                    vfloat32m1_t vnew = __riscv_vfmacc_vf_f32m1(vtmp, -scale, vw, vl);
                    __riscv_vse32_v_f32m1(w + f, vnew, vl);
                    f += (int)vl;
                }
            }
        }
    }

    return total_best_dist / (float)num_samples;
}
