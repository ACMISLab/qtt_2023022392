/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1507
 * Dataset record id: teacher::codenet_35e5c5190f2aaeae_variant_b::grounded_direct_v1
 * sample_id: codenet_35e5c5190f2aaeae_variant_b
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
int convex_polygon_neighborhood_filter(
    const double *poly_x,
    const double *poly_y,
    int vertex_count,
    const double *src,
    int rows,
    int cols,
    double *dst)
{
    if (!poly_x || !poly_y || !src || !dst || vertex_count < 3 || rows < 3 || cols < 3) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        dst[i] = 0.0;
    }

    int written = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            double xp = (double)c + 0.5;
            double yp = (double)r + 0.5;
            int positive = 0;
            int negative = 0;

            for (int i = 0; i < vertex_count; ++i) {
                int j = (i + 1 == vertex_count) ? 0 : (i + 1);
                double x1 = poly_x[i];
                double y1 = poly_y[i];
                double x2 = poly_x[j];
                double y2 = poly_y[j];
                double cross = (x2 - x1) * (yp - y1) - (xp - x1) * (y2 - y1);

                if (cross > 1e-12) {
                    ++positive;
                } else if (cross < -1e-12) {
                    ++negative;
                }
                if (positive && negative) {
                    break;
                }
            }

            if (!(positive && negative)) {
                double acc = 0.0;
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        int idx = (r + dr) * cols + (c + dc);
                        double w;
                        if (dr == 0 && dc == 0) {
                            w = 0.40;
                        } else if (dr == 0 || dc == 0) {
                            w = 0.10;
                        } else {
                            w = 0.05;
                        }
                        acc += src[idx] * w;
                    }
                }
                dst[r * cols + c] = acc;
                ++written;
            }
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int convex_polygon_neighborhood_filter(const double *poly_x, const double *poly_y, int vertex_count, const double *src, int rows, int cols, double *dst)
{
    if (!poly_x || !poly_y || !src || !dst || vertex_count < 3 || rows < 3 || cols < 3) {
        return 0;
    }

    int total = rows * cols;
    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total - i));
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(dst + i, vzero, vl);
        i += (int)vl;
    }

    int written = 0;

    for (int r = 1; r < rows - 1; ++r) {
        int c = 1;
        while (c < cols - 1) {
            while (c < cols - 1) {
                double xp = (double)c + 0.5;
                double yp = (double)r + 0.5;
                int positive = 0;
                int negative = 0;

                for (int vi = 0; vi < vertex_count; ++vi) {
                    int vj = (vi + 1 == vertex_count) ? 0 : (vi + 1);
                    double x1 = poly_x[vi];
                    double y1 = poly_y[vi];
                    double x2 = poly_x[vj];
                    double y2 = poly_y[vj];
                    double cross = (x2 - x1) * (yp - y1) - (xp - x1) * (y2 - y1);

                    if (cross > 1e-12) {
                        ++positive;
                    } else if (cross < -1e-12) {
                        ++negative;
                    }
                    if (positive && negative) {
                        break;
                    }
                }

                if (!(positive && negative)) {
                    break;
                }
                ++c;
            }

            if (c >= cols - 1) {
                break;
            }

            int start = c;
            while (c < cols - 1) {
                double xp = (double)c + 0.5;
                double yp = (double)r + 0.5;
                int positive = 0;
                int negative = 0;

                for (int vi = 0; vi < vertex_count; ++vi) {
                    int vj = (vi + 1 == vertex_count) ? 0 : (vi + 1);
                    double x1 = poly_x[vi];
                    double y1 = poly_y[vi];
                    double x2 = poly_x[vj];
                    double y2 = poly_y[vj];
                    double cross = (x2 - x1) * (yp - y1) - (xp - x1) * (y2 - y1);

                    if (cross > 1e-12) {
                        ++positive;
                    } else if (cross < -1e-12) {
                        ++negative;
                    }
                    if (positive && negative) {
                        break;
                    }
                }

                if (positive && negative) {
                    break;
                }
                ++c;
            }
            int end = c - 1;

            written += (end - start + 1);

            int cc = start;
            while (cc <= end) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(end - cc + 1));

                const double *top = src + (r - 1) * cols + (cc - 1);
                const double *mid = src + r * cols + (cc - 1);
                const double *bot = src + (r + 1) * cols + (cc - 1);

                vfloat64m1_t v_tl = __riscv_vle64_v_f64m1(top, vl);
                vfloat64m1_t v_tc = __riscv_vle64_v_f64m1(top + 1, vl);
                vfloat64m1_t v_tr = __riscv_vle64_v_f64m1(top + 2, vl);

                vfloat64m1_t v_ml = __riscv_vle64_v_f64m1(mid, vl);
                vfloat64m1_t v_mc = __riscv_vle64_v_f64m1(mid + 1, vl);
                vfloat64m1_t v_mr = __riscv_vle64_v_f64m1(mid + 2, vl);

                vfloat64m1_t v_bl = __riscv_vle64_v_f64m1(bot, vl);
                vfloat64m1_t v_bc = __riscv_vle64_v_f64m1(bot + 1, vl);
                vfloat64m1_t v_br = __riscv_vle64_v_f64m1(bot + 2, vl);

                vfloat64m1_t corners = __riscv_vfadd_vv_f64m1(v_tl, v_tr, vl);
                corners = __riscv_vfadd_vv_f64m1(corners, v_bl, vl);
                corners = __riscv_vfadd_vv_f64m1(corners, v_br, vl);

                vfloat64m1_t edges = __riscv_vfadd_vv_f64m1(v_tc, v_ml, vl);
                edges = __riscv_vfadd_vv_f64m1(edges, v_mr, vl);
                edges = __riscv_vfadd_vv_f64m1(edges, v_bc, vl);

                vfloat64m1_t acc = __riscv_vfmul_vf_f64m1(corners, 0.05, vl);
                acc = __riscv_vfmacc_vf_f64m1(acc, 0.10, edges, vl);
                acc = __riscv_vfmacc_vf_f64m1(acc, 0.40, v_mc, vl);

                __riscv_vse64_v_f64m1(dst + r * cols + cc, acc, vl);

                cc += (int)vl;
            }
        }
    }

    return written;
}
