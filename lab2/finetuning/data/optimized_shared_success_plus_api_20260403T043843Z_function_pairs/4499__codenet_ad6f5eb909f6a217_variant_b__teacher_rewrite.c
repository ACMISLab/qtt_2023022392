/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4499
 * Dataset record id: teacher::codenet_ad6f5eb909f6a217_variant_b::grounded_direct_v1
 * sample_id: codenet_ad6f5eb909f6a217_variant_b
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
void binomial_neighborhood_filter(const float *src, float *dst, int rows, int cols, int order) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (order < 1) {
        for (int i = 0; i < rows * cols; ++i) {
            dst[i] = src[i];
        }
        return;
    }

    if (order > 12) {
        order = 12;
    }

    double coeff[13];
    for (int k = 0; k <= order; ++k) {
        double numerator = 1.0;
        double denominator_left = 1.0;
        double denominator_right = 1.0;

        for (int i = 1; i <= order; ++i) {
            numerator *= (double)i;
        }
        for (int i = 1; i <= k; ++i) {
            denominator_left *= (double)i;
        }
        for (int i = 1; i <= order - k; ++i) {
            denominator_right *= (double)i;
        }

        coeff[k] = numerator / (denominator_left * denominator_right);
    }

    int radius = order / 2;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double sum = 0.0;
            double weight_sum = 0.0;

            for (int kr = 0; kr <= order; ++kr) {
                int rr = r + kr - radius;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                for (int kc = 0; kc <= order; ++kc) {
                    int cc = c + kc - radius;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    double w = coeff[kr] * coeff[kc];
                    sum += (double)src[rr * cols + cc] * w;
                    weight_sum += w;
                }
            }

            dst[r * cols + c] = (weight_sum > 0.0) ? (float)(sum / weight_sum) : src[r * cols + c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void binomial_neighborhood_filter(const float *src, float *dst, int rows, int cols, int order)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    if (order < 1) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + i, vl);
            __riscv_vse32_v_f32m1(dst + i, v, vl);
            i += (int)vl;
        }
        return;
    }

    if (order > 12) {
        order = 12;
    }

    double coeff[13];
    coeff[0] = 1.0;
    for (int k = 1; k <= order; ++k) {
        coeff[k] = coeff[k - 1] * (double)(order - k + 1) / (double)k;
    }

    double sum_coeff = 0.0;
    for (int k = 0; k <= order; ++k) {
        sum_coeff += coeff[k];
    }
    double full_weight_sum = sum_coeff * sum_coeff;

    int radius = order / 2;
    int interior_row_begin = radius;
    int interior_row_end = rows - radius;
    int interior_col_begin = radius;
    int interior_col_end = cols - radius;

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;

        if (r >= interior_row_begin && r < interior_row_end && interior_col_begin < interior_col_end && full_weight_sum > 0.0) {
            for (int c = 0; c < interior_col_begin && c < cols; ++c) {
                double sum = 0.0;
                double weight_sum = 0.0;

                for (int kr = 0; kr <= order; ++kr) {
                    int rr = r + kr - radius;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    for (int kc = 0; kc <= order; ++kc) {
                        int cc = c + kc - radius;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }

                        double w = coeff[kr] * coeff[kc];
                        sum += (double)src[rr * cols + cc] * w;
                        weight_sum += w;
                    }
                }

                dst[row_base + c] = (weight_sum > 0.0) ? (float)(sum / weight_sum) : src[row_base + c];
            }

            int c = interior_col_begin;
            while (c < interior_col_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_col_end - c));
                vfloat32m1_t vacc;
                int initialized = 0;

                for (int kr = 0; kr <= order; ++kr) {
                    int rr = r + kr - radius;
                    const float *row_ptr = src + rr * cols;

                    for (int kc = 0; kc <= order; ++kc) {
                        int cc0 = c + kc - radius;
                        const float *base = row_ptr + cc0;
                        float wf = (float)(coeff[kr] * coeff[kc]);
                        vfloat32m1_t v = __riscv_vle32_v_f32m1(base, vl);

                        if (!initialized) {
                            vacc = __riscv_vfmul_vf_f32m1(v, wf, vl);
                            initialized = 1;
                        } else {
                            vacc = __riscv_vfmacc_vf_f32m1(vacc, wf, v, vl);
                        }
                    }
                }

                vacc = __riscv_vfmul_vf_f32m1(vacc, (float)(1.0 / full_weight_sum), vl);
                __riscv_vse32_v_f32m1(dst + row_base + c, vacc, vl);
                c += (int)vl;
            }

            int right_begin = interior_col_end;
            if (right_begin < interior_col_begin) {
                right_begin = interior_col_begin;
            }
            for (int c2 = right_begin; c2 < cols; ++c2) {
                double sum = 0.0;
                double weight_sum = 0.0;

                for (int kr = 0; kr <= order; ++kr) {
                    int rr = r + kr - radius;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    for (int kc = 0; kc <= order; ++kc) {
                        int cc = c2 + kc - radius;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }

                        double w = coeff[kr] * coeff[kc];
                        sum += (double)src[rr * cols + cc] * w;
                        weight_sum += w;
                    }
                }

                dst[row_base + c2] = (weight_sum > 0.0) ? (float)(sum / weight_sum) : src[row_base + c2];
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                double sum = 0.0;
                double weight_sum = 0.0;

                for (int kr = 0; kr <= order; ++kr) {
                    int rr = r + kr - radius;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }

                    for (int kc = 0; kc <= order; ++kc) {
                        int cc = c + kc - radius;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }

                        double w = coeff[kr] * coeff[kc];
                        sum += (double)src[rr * cols + cc] * w;
                        weight_sum += w;
                    }
                }

                dst[row_base + c] = (weight_sum > 0.0) ? (float)(sum / weight_sum) : src[row_base + c];
            }
        }
    }
}
