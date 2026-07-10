/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3204
 * Dataset record id: teacher::codenet_7960f916ce5c436e_variant_b::grounded_direct_v1
 * sample_id: codenet_7960f916ce5c436e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void smooth_matrix_binomial_blocked(const double *src, double *dst, int rows, int cols, int radius) {
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    if (radius < 0) radius = 0;
    if (radius > 15) radius = 15;

    int n = radius * 2;
    int taps = n + 1;
    double kernel[31];
    double norm = 0.0;

    for (int k = 0; k <= n; ++k) {
        int r = k;
        if (r > n - r) r = n - r;
        double coeff = 1.0;
        for (int i = 1; i <= r; ++i) {
            coeff *= (double)(n - r + i);
            coeff /= (double)i;
        }
        kernel[k] = coeff;
        norm += coeff;
    }

    if (norm == 0.0) norm = 1.0;
    for (int i = 0; i < taps; ++i) {
        kernel[i] /= norm;
    }

    const int block_h = 8;
    const int block_w = 16;

    for (int by = 0; by < rows; by += block_h) {
        int y_end = by + block_h;
        if (y_end > rows) y_end = rows;

        for (int bx = 0; bx < cols; bx += block_w) {
            int x_end = bx + block_w;
            if (x_end > cols) x_end = cols;

            for (int y = by; y < y_end; ++y) {
                for (int x = bx; x < x_end; ++x) {
                    double acc = 0.0;
                    double wsum = 0.0;

                    for (int ky = -radius; ky <= radius; ++ky) {
                        int yy = y + ky;
                        if (yy < 0 || yy >= rows) continue;

                        double wy = kernel[ky + radius];
                        const double *row_ptr = src + yy * cols;

                        for (int kx = -radius; kx <= radius; ++kx) {
                            int xx = x + kx;
                            if (xx < 0 || xx >= cols) continue;

                            double w = wy * kernel[kx + radius];
                            acc += row_ptr[xx] * w;
                            wsum += w;
                        }
                    }

                    int idx = y * cols + x;
                    dst[idx] = (wsum > 0.0) ? (acc / wsum) : src[idx];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_binomial_blocked(const double *src, double *dst, int rows, int cols, int radius)
{
    if (!src || !dst || rows <= 0 || cols <= 0) return;
    if (radius < 0) radius = 0;
    if (radius > 15) radius = 15;

    int n = radius * 2;
    int taps = n + 1;
    double kernel[31];
    double norm = 0.0;

    for (int k = 0; k <= n; ++k) {
        int r = k;
        if (r > n - r) r = n - r;
        double coeff = 1.0;
        for (int i = 1; i <= r; ++i) {
            coeff *= (double)(n - r + i);
            coeff /= (double)i;
        }
        kernel[k] = coeff;
        norm += coeff;
    }

    if (norm == 0.0) norm = 1.0;
    for (int i = 0; i < taps; ++i) {
        kernel[i] /= norm;
    }

    const int block_h = 8;
    const int block_w = 16;

    for (int by = 0; by < rows; by += block_h) {
        int y_end = by + block_h;
        if (y_end > rows) y_end = rows;

        for (int bx = 0; bx < cols; bx += block_w) {
            int x_end = bx + block_w;
            if (x_end > cols) x_end = cols;

            for (int y = by; y < y_end; ++y) {
                int interior_l = bx;
                if (interior_l < radius) interior_l = radius;
                int interior_r = x_end;
                if (interior_r > cols - radius) interior_r = cols - radius;
                if (interior_r < interior_l) interior_r = interior_l;

                for (int x = bx; x < interior_l; ++x) {
                    double acc = 0.0;
                    double wsum = 0.0;
                    for (int ky = -radius; ky <= radius; ++ky) {
                        int yy = y + ky;
                        if (yy < 0 || yy >= rows) continue;
                        double wy = kernel[ky + radius];
                        const double *row_ptr = src + yy * cols;
                        for (int kx = -radius; kx <= radius; ++kx) {
                            int xx = x + kx;
                            if (xx < 0 || xx >= cols) continue;
                            double w = wy * kernel[kx + radius];
                            acc += row_ptr[xx] * w;
                            wsum += w;
                        }
                    }
                    int idx = y * cols + x;
                    dst[idx] = (wsum > 0.0) ? (acc / wsum) : src[idx];
                }

                if (interior_l < interior_r) {
                    int ky_begin = -radius;
                    int ky_end = radius;
                    if (y + ky_begin < 0) ky_begin = -y;
                    if (y + ky_end >= rows) ky_end = rows - 1 - y;

                    double wsum_y = 0.0;
                    for (int ky = ky_begin; ky <= ky_end; ++ky) {
                        wsum_y += kernel[ky + radius];
                    }
                    if (wsum_y == 0.0) wsum_y = 1.0;

                    int out_base = y * cols;
                    int x = interior_l;
                    while (x < interior_r) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(interior_r - x));
                        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

                        for (int ky = ky_begin; ky <= ky_end; ++ky) {
                            const double *row_base = src + (y + ky) * cols + (x - radius);
                            double wy = kernel[ky + radius];

                            for (int kx = 0; kx < taps; ++kx) {
                                double w = wy * kernel[kx];
                                vfloat64m1_t vsrc = __riscv_vle64_v_f64m1(row_base + kx, vl);
                                vacc = __riscv_vfmacc_vf_f64m1(vacc, w, vsrc, vl);
                            }
                        }

                        vacc = __riscv_vfdiv_vf_f64m1(vacc, wsum_y, vl);
                        __riscv_vse64_v_f64m1(dst + out_base + x, vacc, vl);
                        x += (int)vl;
                    }
                }

                for (int x = interior_r; x < x_end; ++x) {
                    double acc = 0.0;
                    double wsum = 0.0;
                    for (int ky = -radius; ky <= radius; ++ky) {
                        int yy = y + ky;
                        if (yy < 0 || yy >= rows) continue;
                        double wy = kernel[ky + radius];
                        const double *row_ptr = src + yy * cols;
                        for (int kx = -radius; kx <= radius; ++kx) {
                            int xx = x + kx;
                            if (xx < 0 || xx >= cols) continue;
                            double w = wy * kernel[kx + radius];
                            acc += row_ptr[xx] * w;
                            wsum += w;
                        }
                    }
                    int idx = y * cols + x;
                    dst[idx] = (wsum > 0.0) ? (acc / wsum) : src[idx];
                }
            }
        }
    }
}
