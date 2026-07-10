/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0448
 * Dataset record id: teacher::codenet_0a75eef967f27391_variant_b::grounded_direct_v1
 * sample_id: codenet_0a75eef967f27391_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int polygon_masked_neighborhood_accumulate(
    const float *input,
    int rows,
    int cols,
    const float *poly_x,
    const float *poly_y,
    int vertex_count,
    float *output
) {
    if (!input || !poly_x || !poly_y || !output || rows <= 0 || cols <= 0 || vertex_count < 3) {
        return 0;
    }

    int selected = 0;
    const double eps = 1e-12;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double px = (double)c + 0.5;
            double py = (double)r + 0.5;
            int inside = 0;
            int on_edge = 0;

            for (int i = 0; i < vertex_count; ++i) {
                int j = (i + 1 == vertex_count) ? 0 : (i + 1);

                double ax = poly_x[i] - px;
                double ay = poly_y[i] - py;
                double bx = poly_x[j] - px;
                double by = poly_y[j] - py;

                if (ay > by) {
                    double tx = ax, ty = ay;
                    ax = bx; ay = by;
                    bx = tx; by = ty;
                }

                double cross = ax * by - ay * bx;
                double dot = ax * bx + ay * by;

                if (ay <= 0.0 && 0.0 < by && cross < 0.0) {
                    inside = !inside;
                }
                if (cross > -eps && cross < eps && dot <= 0.0) {
                    on_edge = 1;
                    break;
                }
            }

            if (inside || on_edge) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                float sum = 0.0f;

                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += input[rr * cols + cc];
                    }
                }

                output[r * cols + c] = sum;
                ++selected;
            } else {
                output[r * cols + c] = 0.0f;
            }
        }
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int polygon_masked_neighborhood_accumulate(const float *input, int rows, int cols, const float *poly_x, const float *poly_y, int vertex_count, float *output)
{
    if (!input || !poly_x || !poly_y || !output || rows <= 0 || cols <= 0 || vertex_count < 3) {
        return 0;
    }

    int selected = 0;
    const double eps = 1e-12;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double px = (double)c + 0.5;
            double py = (double)r + 0.5;
            int inside = 0;
            int on_edge = 0;

            for (int i = 0; i < vertex_count; ++i) {
                int j = (i + 1 == vertex_count) ? 0 : (i + 1);

                double ax = (double)poly_x[i] - px;
                double ay = (double)poly_y[i] - py;
                double bx = (double)poly_x[j] - px;
                double by = (double)poly_y[j] - py;

                if (ay > by) {
                    double tx = ax, ty = ay;
                    ax = bx;
                    ay = by;
                    bx = tx;
                    by = ty;
                }

                double cross = ax * by - ay * bx;
                double dot = ax * bx + ay * by;

                if (ay <= 0.0 && 0.0 < by && cross < 0.0) {
                    inside = !inside;
                }
                if (cross > -eps && cross < eps && dot <= 0.0) {
                    on_edge = 1;
                    break;
                }
            }

            if (inside || on_edge) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;
                float sum = 0.0f;

                for (int rr = r0; rr <= r1; ++rr) {
                    const float *row_ptr = input + rr * cols + c0;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c0 + 1));
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(row_ptr, vl);
                    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(sum, vl);
                    vacc = __riscv_vfredosum_vs_f32m1_f32m1(v, vacc, vl);
                    sum = __riscv_vfmv_f_s_f32m1_f32(vacc);
                }

                output[r * cols + c] = sum;
                ++selected;
            } else {
                output[r * cols + c] = 0.0f;
            }
        }
    }

    return selected;
}
