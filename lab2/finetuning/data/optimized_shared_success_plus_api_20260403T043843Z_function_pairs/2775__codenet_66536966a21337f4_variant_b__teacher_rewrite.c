/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2775
 * Dataset record id: teacher::codenet_66536966a21337f4_variant_b::grounded_direct_v1
 * sample_id: codenet_66536966a21337f4_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
void sgd_update_dense_layer(const double *inputs,
                            const double *targets,
                            double *weights,
                            double *bias,
                            int sample_count,
                            int input_dim,
                            int output_dim,
                            int col_block,
                            double eta) {
    if (!inputs || !targets || !weights || !bias) return;
    if (sample_count <= 0 || input_dim <= 0 || output_dim <= 0) return;
    if (col_block <= 0) col_block = 8;

    for (int n = 0; n < sample_count; ++n) {
        const double *x_row = inputs + n * input_dim;
        const double *t_row = targets + n * output_dim;

        for (int o = 0; o < output_dim; ++o) {
            double *w_row = weights + o * input_dim;
            double pred = bias[o];

            for (int c0 = 0; c0 < input_dim; c0 += col_block) {
                int c_end = c0 + col_block;
                if (c_end > input_dim) c_end = input_dim;
                for (int c = c0; c < c_end; ++c) {
                    pred += w_row[c] * x_row[c];
                }
            }

            double error = t_row[o] - pred;
            double correction = eta * error;

            for (int c0 = 0; c0 < input_dim; c0 += col_block) {
                int c_end = c0 + col_block;
                if (c_end > input_dim) c_end = input_dim;
                for (int c = c0; c < c_end; ++c) {
                    w_row[c] += correction * x_row[c];
                }
            }

            bias[o] += correction;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sgd_update_dense_layer(const double *inputs, const double *targets, double *weights, double *bias, int sample_count, int input_dim, int output_dim, int col_block, double eta)
{
    if (!inputs || !targets || !weights || !bias) return;
    if (sample_count <= 0 || input_dim <= 0 || output_dim <= 0) return;
    if (col_block <= 0) col_block = 8;

    const size_t dim = (size_t)input_dim;
    const size_t vlmax = __riscv_vsetvl_e64m1(dim);
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);

    for (int n = 0; n < sample_count; ++n) {
        const double *x_row = inputs + (size_t)n * dim;
        const double *t_row = targets + (size_t)n * (size_t)output_dim;

        for (int o = 0; o < output_dim; ++o) {
            double *w_row = weights + (size_t)o * dim;
            double pred = bias[o];

            size_t c = 0;
            vfloat64m1_t vpred = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            for (; c + vlmax <= dim; c += vlmax) {
                vfloat64m1_t vw = __riscv_vle64_v_f64m1(w_row + c, vlmax);
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x_row + c, vlmax);
                vpred = __riscv_vfmacc_vv_f64m1(vpred, vw, vx, vlmax);
            }
            pred += __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(vpred, vzero, vlmax));
            for (; c < dim; ++c) {
                pred += w_row[c] * x_row[c];
            }

            double error = t_row[o] - pred;
            double correction = eta * error;

            c = 0;
            while (c < dim) {
                size_t vl = __riscv_vsetvl_e64m1(dim - c);
                vfloat64m1_t vw = __riscv_vle64_v_f64m1(w_row + c, vl);
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x_row + c, vl);
                vw = __riscv_vfmacc_vf_f64m1(vw, correction, vx, vl);
                __riscv_vse64_v_f64m1(w_row + c, vw, vl);
                c += vl;
            }

            bias[o] += correction;
        }
    }
}
