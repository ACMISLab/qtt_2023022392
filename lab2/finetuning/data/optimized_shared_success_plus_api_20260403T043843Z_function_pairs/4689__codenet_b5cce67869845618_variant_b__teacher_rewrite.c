/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4689
 * Dataset record id: teacher::codenet_b5cce67869845618_variant_b::grounded_direct_v1
 * sample_id: codenet_b5cce67869845618_variant_b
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
void binomial_smooth_2d(const float *src, float *dst, int rows, int cols, int radius)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (radius < 0) {
        radius = 0;
    } else if (radius > 16) {
        radius = 16;
    }

    {
        int kernel_len = radius * 2 + 1;
        int coeff[33];
        int i, r, c, kr, kc;

        coeff[0] = 1;
        for (i = 0; i < kernel_len - 1; ++i) {
            long long val = (long long)coeff[i] * (long long)(kernel_len - 1 - i);
            coeff[i + 1] = (int)(val / (i + 1));
        }

        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                double weighted_sum = 0.0;
                double weight_sum = 0.0;

                for (kr = 0; kr < kernel_len; ++kr) {
                    int rr = r + kr - radius;
                    int wr;
                    const float *row_ptr;

                    if (rr < 0) {
                        rr = 0;
                    } else if (rr >= rows) {
                        rr = rows - 1;
                    }

                    row_ptr = src + rr * cols;
                    wr = coeff[kr];

                    for (kc = 0; kc < kernel_len; ++kc) {
                        int cc = c + kc - radius;
                        int w;

                        if (cc < 0) {
                            cc = 0;
                        } else if (cc >= cols) {
                            cc = cols - 1;
                        }

                        w = wr * coeff[kc];
                        weighted_sum += (double)row_ptr[cc] * (double)w;
                        weight_sum += (double)w;
                    }
                }

                dst[r * cols + c] = (float)(weighted_sum / weight_sum);
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void binomial_smooth_2d(const float *src, float *dst, int rows, int cols, int radius)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (radius < 0) {
        radius = 0;
    } else if (radius > 16) {
        radius = 16;
    }

    {
        int kernel_len = radius * 2 + 1;
        int coeff[33];
        int i, r, c, kr, kc;
        double weight_sum = 0.0;

        coeff[0] = 1;
        for (i = 0; i < kernel_len - 1; ++i) {
            long long val = (long long)coeff[i] * (long long)(kernel_len - 1 - i);
            coeff[i + 1] = (int)(val / (i + 1));
        }

        for (kr = 0; kr < kernel_len; ++kr) {
            int wr = coeff[kr];
            for (kc = 0; kc < kernel_len; ++kc) {
                int w = wr * coeff[kc];
                weight_sum += (double)w;
            }
        }

        for (r = 0; r < rows; ++r) {
            int mid_begin = radius;
            int mid_end = cols - radius;

            if (mid_begin < 0) {
                mid_begin = 0;
            }
            if (mid_end < mid_begin) {
                mid_end = mid_begin;
            }
            if (mid_end > cols) {
                mid_end = cols;
            }

            for (c = 0; c < mid_begin && c < cols; ++c) {
                double weighted_sum = 0.0;
                for (kr = 0; kr < kernel_len; ++kr) {
                    int rr = r + kr - radius;
                    int wr;
                    const float *row_ptr;

                    if (rr < 0) {
                        rr = 0;
                    } else if (rr >= rows) {
                        rr = rows - 1;
                    }

                    row_ptr = src + rr * cols;
                    wr = coeff[kr];

                    for (kc = 0; kc < kernel_len; ++kc) {
                        int cc = c + kc - radius;
                        int w;

                        if (cc < 0) {
                            cc = 0;
                        } else if (cc >= cols) {
                            cc = cols - 1;
                        }

                        w = wr * coeff[kc];
                        weighted_sum += (double)row_ptr[cc] * (double)w;
                    }
                }
                dst[r * cols + c] = (float)(weighted_sum / weight_sum);
            }

            c = mid_begin;
            while (c < mid_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(mid_end - c));
                vfloat64m2_t acc = __riscv_vfmv_v_f_f64m2(0.0, vl);

                for (kr = 0; kr < kernel_len; ++kr) {
                    int rr = r + kr - radius;
                    const float *row_ptr;
                    int wr, row_base;

                    if (rr < 0) {
                        rr = 0;
                    } else if (rr >= rows) {
                        rr = rows - 1;
                    }

                    row_ptr = src + rr * cols;
                    wr = coeff[kr];
                    row_base = c - radius;

                    for (kc = 0; kc < kernel_len; ++kc) {
                        int w = wr * coeff[kc];
                        const float *base = row_ptr + (row_base + kc);
                        vfloat32m1_t v32 = __riscv_vle32_v_f32m1(base, vl);
                        vfloat64m2_t v64 = __riscv_vfwcvt_f_f_v_f64m2(v32, vl);
                        acc = __riscv_vfmacc_vf_f64m2(acc, (double)w, v64, vl);
                    }
                }

                acc = __riscv_vfdiv_vf_f64m2(acc, weight_sum, vl);
                vfloat32m1_t out = __riscv_vfncvt_f_f_w_f32m1(acc, vl);
                __riscv_vse32_v_f32m1(dst + r * cols + c, out, vl);
                c += (int)vl;
            }

            for (; c < cols; ++c) {
                double weighted_sum = 0.0;
                for (kr = 0; kr < kernel_len; ++kr) {
                    int rr = r + kr - radius;
                    int wr;
                    const float *row_ptr;

                    if (rr < 0) {
                        rr = 0;
                    } else if (rr >= rows) {
                        rr = rows - 1;
                    }

                    row_ptr = src + rr * cols;
                    wr = coeff[kr];

                    for (kc = 0; kc < kernel_len; ++kc) {
                        int cc = c + kc - radius;
                        int w;

                        if (cc < 0) {
                            cc = 0;
                        } else if (cc >= cols) {
                            cc = cols - 1;
                        }

                        w = wr * coeff[kc];
                        weighted_sum += (double)row_ptr[cc] * (double)w;
                    }
                }
                dst[r * cols + c] = (float)(weighted_sum / weight_sum);
            }
        }
    }
}
