/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1043
 * Dataset record id: teacher::codenet_24f2a5e41552395e_variant_b::grounded_direct_v1
 * sample_id: codenet_24f2a5e41552395e_variant_b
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
int smooth_matrix_binomial(const double *src, double *dst, int rows, int cols, int radius)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (radius <= 0) {
        for (int i = 0; i < rows * cols; ++i) {
            dst[i] = src[i];
        }
        return 0;
    }

    if (radius > 15) {
        radius = 15;
    }

    int n = 2 * radius;
    double coeff[31];
    coeff[0] = 1.0;

    for (int i = 1; i <= n; ++i) {
        coeff[i] = coeff[i - 1] * (double)(n - i + 1) / (double)i;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double weighted_sum = 0.0;
            double weight_total = 0.0;

            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;

                double wy = coeff[dy + radius];
                const double *row_ptr = src + rr * cols;

                for (int dx = -radius; dx <= radius; ++dx) {
                    int cc = c + dx;
                    if (cc < 0) cc = 0;
                    if (cc >= cols) cc = cols - 1;

                    double w = wy * coeff[dx + radius];
                    weighted_sum += row_ptr[cc] * w;
                    weight_total += w;
                }
            }

            dst[r * cols + c] = (weight_total > 0.0) ? (weighted_sum / weight_total) : src[r * cols + c];
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_binomial(const double *src, double *dst, int rows, int cols, int radius)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (radius <= 0) {
        int total = rows * cols;
        for (int i = 0; i < total; ++i) {
            dst[i] = src[i];
        }
        return 0;
    }

    if (radius > 15) {
        radius = 15;
    }

    int n = 2 * radius;
    double coeff[31];
    coeff[0] = 1.0;
    for (int i = 1; i <= n; ++i) {
        coeff[i] = coeff[i - 1] * (double)(n - i + 1) / (double)i;
    }

    double weight_total = 0.0;
    for (int dy = -radius; dy <= radius; ++dy) {
        double wy = coeff[dy + radius];
        for (int dx = -radius; dx <= radius; ++dx) {
            weight_total += wy * coeff[dx + radius];
        }
    }

    if (weight_total <= 0.0) {
        int total = rows * cols;
        for (int i = 0; i < total; ++i) {
            dst[i] = src[i];
        }
        return 0;
    }

    int left = radius;
    if (left > cols) {
        left = cols;
    }
    int right = cols - radius;
    if (right < left) {
        right = left;
    }

    for (int r = 0; r < rows; ++r) {
        double *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)cols;
        for (int c = 0; c < left; ++c) {
            double weighted_sum = 0.0;
            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;

                double wy = coeff[dy + radius];
                const double *row_ptr = src + rr * cols;

                for (int dx = -radius; dx <= radius; ++dx) {
                    int cc = c + dx;
                    if (cc < 0) cc = 0;
                    if (cc >= cols) cc = cols - 1;

                    double w = wy * coeff[dx + radius];
                    weighted_sum += row_ptr[cc] * w;
                }
            }
            dst_row[c] = weighted_sum / weight_total;
        }

        int c = left;
        while (c < right) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(right - c));
            vfloat64m1_t acc_vec;
            int first = 1;

            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;

                const double *row_ptr = src + rr * cols;
                double wy = coeff[dy + radius];

                for (int dx = -radius; dx <= radius; ++dx) {
                    double w = wy * coeff[dx + radius];
                    vfloat64m1_t x = __riscv_vle64_v_f64m1(row_ptr + (ptrdiff_t)(c + dx), vl);
                    if (first) {
                        acc_vec = __riscv_vfmul_vf_f64m1(x, w, vl);
                        first = 0;
                    } else {
                        vfloat64m1_t prod = __riscv_vfmul_vf_f64m1(x, w, vl);
                        acc_vec = __riscv_vfadd_vv_f64m1(acc_vec, prod, vl);
                    }
                }
            }

            vfloat64m1_t out = __riscv_vfdiv_vf_f64m1(acc_vec, weight_total, vl);
            __riscv_vse64_v_f64m1(dst_row + c, out, vl);

            c += (int)vl;
        }

        for (; c < cols; ++c) {
            double weighted_sum = 0.0;
            for (int dy = -radius; dy <= radius; ++dy) {
                int rr = r + dy;
                if (rr < 0) rr = 0;
                if (rr >= rows) rr = rows - 1;

                double wy = coeff[dy + radius];
                const double *row_ptr = src + rr * cols;

                for (int dx = -radius; dx <= radius; ++dx) {
                    int cc = c + dx;
                    if (cc < 0) cc = 0;
                    if (cc >= cols) cc = cols - 1;

                    double w = wy * coeff[dx + radius];
                    weighted_sum += row_ptr[cc] * w;
                }
            }
            dst_row[c] = weighted_sum / weight_total;
        }
    }

    return 0;
}
