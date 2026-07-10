/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5453
 * Dataset record id: teacher::codenet_d8f271e4248e70f1_variant_b::grounded_direct_v1
 * sample_id: codenet_d8f271e4248e70f1_variant_b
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
void compute_neighborhood_feature_distance(const float *weights,
                                          const float *feature_vec,
                                          float *out_map,
                                          int rows,
                                          int cols,
                                          int num_features,
                                          int radius)
{
    int x, y, dx, dy, kb, k;

    if (!weights || !feature_vec || !out_map ||
        rows <= 0 || cols <= 0 || num_features <= 0 || radius < 0) {
        return;
    }

    for (x = 0; x < rows; ++x) {
        for (y = 0; y < cols; ++y) {
            float accum = 0.0f;

            for (dx = -radius; dx <= radius; ++dx) {
                int nx = x + dx;
                if (nx < 0 || nx >= rows) {
                    continue;
                }

                for (dy = -radius; dy <= radius; ++dy) {
                    int ny = y + dy;
                    float local = 0.0f;
                    int adx, ady, base;

                    if (ny < 0 || ny >= cols) {
                        continue;
                    }

                    adx = (dx < 0) ? -dx : dx;
                    ady = (dy < 0) ? -dy : dy;
                    base = (nx * cols + ny) * num_features;

                    for (kb = 0; kb < num_features; kb += 4) {
                        int kend = kb + 4;
                        if (kend > num_features) {
                            kend = num_features;
                        }
                        for (k = kb; k < kend; ++k) {
                            float diff = weights[base + k] - feature_vec[k];
                            local += diff * diff;
                        }
                    }

                    accum += local / (1.0f + (float)(adx + ady));
                }
            }

            out_map[x * cols + y] = accum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_neighborhood_feature_distance(const float *weights,
                                           const float *feature_vec,
                                           float *out_map, int rows, int cols,
                                           int num_features, int radius)
{
    if (!weights || !feature_vec || !out_map || rows <= 0 || cols <= 0 ||
        num_features <= 0 || radius < 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)num_features);
    const vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    for (int x = 0; x < rows; ++x) {
        const int xoff = x * cols;
        for (int y = 0; y < cols; ++y) {
            float accum = 0.0f;

            for (int dx = -radius; dx <= radius; ++dx) {
                const int nx = x + dx;
                if (nx < 0 || nx >= rows) {
                    continue;
                }
                const int adx = (dx < 0) ? -dx : dx;

                for (int dy = -radius; dy <= radius; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= cols) {
                        continue;
                    }

                    const int ady = (dy < 0) ? -dy : dy;
                    const int base = (nx * cols + ny) * num_features;
                    const float *wptr = weights + base;
                    const float *fptr = feature_vec;

                    vfloat32m1_t vacc = vzero;
                    int remaining = num_features;
                    while (remaining > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                        vfloat32m1_t vw = __riscv_vle32_v_f32m1(wptr, vl);
                        vfloat32m1_t vf = __riscv_vle32_v_f32m1(fptr, vl);
                        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vw, vf, vl);
                        vfloat32m1_t vterm = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
                        vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vterm, vl);

                        wptr += (ptrdiff_t)vl;
                        fptr += (ptrdiff_t)vl;
                        remaining -= (int)vl;
                    }

                    vfloat32m1_t vsum =
                        __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                    float local;
                    __riscv_vse32_v_f32m1(&local, vsum, 1);

                    accum += local / (1.0f + (float)(adx + ady));
                }
            }

            out_map[xoff + y] = accum;
        }
    }
}
