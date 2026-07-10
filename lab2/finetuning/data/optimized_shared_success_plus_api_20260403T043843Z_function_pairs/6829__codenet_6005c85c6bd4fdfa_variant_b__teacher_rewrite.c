/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6829
 * Dataset record id: teacher::codenet_6005c85c6bd4fdfa_variant_b::grounded_direct_v1
 * sample_id: codenet_6005c85c6bd4fdfa_variant_b
 * split: val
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
int smooth_matrix_binomial_block(const float *src, float *dst, int rows, int cols, int radius) {
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 1 || radius > 6) {
        return -1;
    }

    int coeff[13];
    int order = radius * 2;
    coeff[0] = 1;
    long long comb = 1;
    for (int i = 1; i <= order; ++i) {
        comb = (comb * (order - i + 1)) / i;
        coeff[i] = (int)comb;
    }

    const int tile = 4;
    for (int br = 0; br < rows; br += tile) {
        int r_end = br + tile;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += tile) {
            int c_end = bc + tile;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    double acc = 0.0;
                    double wsum = 0.0;

                    for (int dy = -radius; dy <= radius; ++dy) {
                        int rr = r + dy;
                        if ((unsigned)rr >= (unsigned)rows) continue;

                        int wy = coeff[dy + radius];
                        int row_base = rr * cols;

                        for (int dx = -radius; dx <= radius; ++dx) {
                            int cc = c + dx;
                            if ((unsigned)cc >= (unsigned)cols) continue;

                            int wx = coeff[dx + radius];
                            int w = wy * wx;
                            acc += (double)src[row_base + cc] * (double)w;
                            wsum += (double)w;
                        }
                    }

                    dst[r * cols + c] = (float)(acc / wsum);
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_matrix_binomial_block(const float *src, float *dst, int rows, int cols, int radius) {
    if (!src || !dst || rows <= 0 || cols <= 0 || radius < 1 || radius > 6) {
        return -1;
    }

    int coeff[13];
    int order = radius * 2;
    coeff[0] = 1;
    long long comb = 1;
    for (int i = 1; i <= order; ++i) {
        comb = (comb * (order - i + 1)) / i;
        coeff[i] = (int)comb;
    }

    long long sum1d = 0;
    for (int i = 0; i <= order; ++i) {
        sum1d += (long long)coeff[i];
    }
    const double full_wsum = (double)(sum1d * sum1d);

    for (int r = 0; r < rows; ++r) {
        int interior_row = (r >= radius && r < rows - radius);

        if (interior_row && cols > 2 * radius) {
            for (int c = 0; c < radius; ++c) {
                double acc = 0.0, wsum = 0.0;
                for (int dy = -radius; dy <= radius; ++dy) {
                    int rr = r + dy;
                    if ((unsigned)rr >= (unsigned)rows) continue;
                    int wy = coeff[dy + radius];
                    int row_base = rr * cols;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        int cc = c + dx;
                        if ((unsigned)cc >= (unsigned)cols) continue;
                        int w = wy * coeff[dx + radius];
                        acc += (double)src[row_base + cc] * (double)w;
                        wsum += (double)w;
                    }
                }
                dst[r * cols + c] = (float)(acc / wsum);
            }

            int c = radius;
            int c_end = cols - radius;
            while (c < c_end) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(c_end - c));
                vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vl);

                for (int dy = -radius; dy <= radius; ++dy) {
                    int row_base = (r + dy) * cols;
                    int wy = coeff[dy + radius];
                    for (int dx = -radius; dx <= radius; ++dx) {
                        int w = wy * coeff[dx + radius];
                        vfloat32m1_t vsrc32 = __riscv_vle32_v_f32m1(src + row_base + c + dx, vl);
                        vfloat64m2_t vsrc64 = __riscv_vfwcvt_f_f_v_f64m2(vsrc32, vl);
                        vfloat64m2_t vterm = __riscv_vfmul_vf_f64m2(vsrc64, (double)w, vl);
                        vacc = __riscv_vfadd_vv_f64m2(vacc, vterm, vl);
                    }
                }

                vfloat64m2_t vres64 = __riscv_vfdiv_vf_f64m2(vacc, full_wsum, vl);
                vfloat32m1_t vres32 = __riscv_vfncvt_f_f_w_f32m1(vres64, vl);
                __riscv_vse32_v_f32m1(dst + r * cols + c, vres32, vl);
                c += (int)vl;
            }

            for (int c2 = cols - radius; c2 < cols; ++c2) {
                double acc = 0.0, wsum = 0.0;
                for (int dy = -radius; dy <= radius; ++dy) {
                    int rr = r + dy;
                    if ((unsigned)rr >= (unsigned)rows) continue;
                    int wy = coeff[dy + radius];
                    int row_base = rr * cols;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        int cc = c2 + dx;
                        if ((unsigned)cc >= (unsigned)cols) continue;
                        int w = wy * coeff[dx + radius];
                        acc += (double)src[row_base + cc] * (double)w;
                        wsum += (double)w;
                    }
                }
                dst[r * cols + c2] = (float)(acc / wsum);
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                double acc = 0.0, wsum = 0.0;
                for (int dy = -radius; dy <= radius; ++dy) {
                    int rr = r + dy;
                    if ((unsigned)rr >= (unsigned)rows) continue;
                    int wy = coeff[dy + radius];
                    int row_base = rr * cols;
                    for (int dx = -radius; dx <= radius; ++dx) {
                        int cc = c + dx;
                        if ((unsigned)cc >= (unsigned)cols) continue;
                        int w = wy * coeff[dx + radius];
                        acc += (double)src[row_base + cc] * (double)w;
                        wsum += (double)w;
                    }
                }
                dst[r * cols + c] = (float)(acc / wsum);
            }
        }
    }

    return 0;
}
