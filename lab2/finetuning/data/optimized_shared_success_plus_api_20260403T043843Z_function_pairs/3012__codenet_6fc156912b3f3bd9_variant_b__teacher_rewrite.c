/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3012
 * Dataset record id: teacher::codenet_6fc156912b3f3bd9_variant_b::grounded_direct_v1
 * sample_id: codenet_6fc156912b3f3bd9_variant_b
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
void update_block_kernel_from_error(const double *input, int rows, int cols,
                                    double *kernel, int ksize,
                                    double eta, double prediction_error,
                                    double *bias)
{
    if (!input || !kernel || !bias || rows <= 0 || cols <= 0 || ksize <= 0) {
        return;
    }

    const int half = ksize / 2;
    const double correction_factor = eta * prediction_error;

    for (int kr = 0; kr < ksize; ++kr) {
        const int dr = kr - half;
        for (int kc = 0; kc < ksize; ++kc) {
            const int dc = kc - half;
            double neighborhood_sum = 0.0;
            int sample_count = 0;

            for (int r = half; r < rows - half; ++r) {
                const int rr = r + dr;
                const int row_offset = rr * cols;
                for (int c = half; c < cols - half; ++c) {
                    const int cc = c + dc;
                    neighborhood_sum += input[row_offset + cc];
                    ++sample_count;
                }
            }

            if (sample_count > 0) {
                kernel[kr * ksize + kc] += correction_factor * (neighborhood_sum / (double)sample_count);
            }
        }
    }

    *bias += correction_factor;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_block_kernel_from_error(const double *input, int rows, int cols, double *kernel, int ksize, double eta, double prediction_error, double *bias)
{
    if (!input || !kernel || !bias || rows <= 0 || cols <= 0 || ksize <= 0) {
        return;
    }

    const int half = ksize / 2;
    const double correction_factor = eta * prediction_error;
    const int inner_rows = rows - 2 * half;
    const int inner_cols = cols - 2 * half;

    if (inner_rows <= 0 || inner_cols <= 0) {
        *bias += correction_factor;
        return;
    }

    const double inv_sample_count = correction_factor / ((double)inner_rows * (double)inner_cols);
    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)inner_cols);

    for (int kr = 0; kr < ksize; ++kr) {
        const int dr = kr - half;
        double *kernel_row = kernel + (int64_t)kr * ksize;
        for (int kc = 0; kc < ksize; ++kc) {
            const int dc = kc - half;
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

            for (int r = 0; r < inner_rows; ++r) {
                const int rr = (half + r) + dr;
                const double *row_ptr = input + (int64_t)rr * cols + (half + dc);
                int c = 0;
                while (c < inner_cols) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(inner_cols - c));
                    vfloat64m1_t vx = __riscv_vle64_v_f64m1(row_ptr + c, vl);
                    vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
                    c += (int)vl;
                }
            }

            (void)__riscv_vsetvl_e64m1(vlmax);
            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
            double neighborhood_sum = 0.0;
            (void)__riscv_vsetvl_e64m1(1);
            __riscv_vse64_v_f64m1(&neighborhood_sum, vred, 1);

            kernel_row[kc] += neighborhood_sum * inv_sample_count;
        }
    }

    *bias += correction_factor;
}
