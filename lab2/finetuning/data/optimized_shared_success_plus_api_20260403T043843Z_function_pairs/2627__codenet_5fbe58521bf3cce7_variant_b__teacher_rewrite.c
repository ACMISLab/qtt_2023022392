/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2627
 * Dataset record id: teacher::codenet_5fbe58521bf3cce7_variant_b::grounded_direct_v1
 * sample_id: codenet_5fbe58521bf3cce7_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
double neighborhood_response_with_penalty(
    const double *grid,
    int height,
    int width,
    int center_y,
    int center_x,
    int radius,
    const double *weights
) {
    if (!grid || !weights || height <= 0 || width <= 0 || radius < 0) {
        return 0.0;
    }

    const int span = radius * 2 + 1;
    double accum = 0.0;
    double penalty = 0.0;

    int dy = -radius;
    while (dy <= radius) {
        int dx = -radius;
        while (dx <= radius) {
            int y = center_y + dy;
            int x = center_x + dx;
            double w = weights[(dy + radius) * span + (dx + radius)];

            if (y >= 0 && y < height && x >= 0 && x < width) {
                accum += grid[y * width + x] * w;
            } else {
                int oy = 0;
                int ox = 0;

                if (y < 0) {
                    oy = -y;
                } else if (y >= height) {
                    oy = y - (height - 1);
                }

                if (x < 0) {
                    ox = -x;
                } else if (x >= width) {
                    ox = x - (width - 1);
                }

                penalty += w * 0.5 * ((double)oy * (double)oy + (double)ox * (double)ox);
            }

            ++dx;
        }
        ++dy;
    }

    return accum - penalty;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double neighborhood_response_with_penalty(const double *grid, int height, int width, int center_y, int center_x, int radius, const double *weights)
{
    if (!grid || !weights || height <= 0 || width <= 0 || radius < 0) {
        return 0.0;
    }

    const int span = radius * 2 + 1;
    double accum = 0.0;
    double penalty = 0.0;

    for (int dy = -radius; dy <= radius; ++dy) {
        const int y = center_y + dy;
        const double *wrow = weights + (dy + radius) * span;

        if ((unsigned)y >= (unsigned)height) {
            const int oy = (y < 0) ? -y : (y - (height - 1));
            const double oy2 = (double)oy * (double)oy;
            for (int dx = -radius; dx <= radius; ++dx) {
                const int x = center_x + dx;
                int ox = 0;
                if (x < 0) {
                    ox = -x;
                } else if (x >= width) {
                    ox = x - (width - 1);
                }
                const double w = wrow[dx + radius];
                const double ox2 = (double)ox * (double)ox;
                penalty += w * 0.5 * (oy2 + ox2);
            }
            continue;
        }

        const double *grow = grid + (size_t)y * (size_t)width;
        int valid_dx_start = (-center_x > -radius) ? -center_x : -radius;
        const int right_limit = (width - 1 - center_x < radius) ? (width - 1 - center_x) : radius;
        int valid_dx_end = right_limit;

        for (int dx = -radius; dx < valid_dx_start; ++dx) {
            const int x = center_x + dx;
            int ox = 0;
            if (x < 0) {
                ox = -x;
            } else if (x >= width) {
                ox = x - (width - 1);
            }
            const double w = wrow[dx + radius];
            penalty += w * 0.5 * ((double)ox * (double)ox);
        }

        if (valid_dx_start <= valid_dx_end) {
            const int total = valid_dx_end - valid_dx_start + 1;
            const double *gptr = grow + (center_x + valid_dx_start);
            const double *wptr = wrow + (valid_dx_start + radius);

            const size_t vlmax = __riscv_vsetvl_e64m1((size_t)total);
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

            int processed = 0;
            while (processed < total) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(total - processed));
                vfloat64m1_t vg = __riscv_vle64_v_f64m1(gptr + processed, vl);
                vfloat64m1_t vw = __riscv_vle64_v_f64m1(wptr + processed, vl);
                vacc = __riscv_vfmacc_vv_f64m1(vacc, vg, vw, vl);
                processed += (int)vl;
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
            accum += __riscv_vfmv_f_s_f64m1_f64(vsum);
        }

        for (int dx = valid_dx_end + 1; dx <= radius; ++dx) {
            const int x = center_x + dx;
            int ox = 0;
            if (x < 0) {
                ox = -x;
            } else if (x >= width) {
                ox = x - (width - 1);
            }
            const double w = wrow[dx + radius];
            penalty += w * 0.5 * ((double)ox * (double)ox);
        }
    }

    return accum - penalty;
}
