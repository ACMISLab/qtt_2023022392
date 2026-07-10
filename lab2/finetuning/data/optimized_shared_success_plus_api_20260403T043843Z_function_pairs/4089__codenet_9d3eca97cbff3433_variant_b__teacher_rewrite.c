/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4089
 * Dataset record id: teacher::codenet_9d3eca97cbff3433_variant_b::grounded_direct_v1
 * sample_id: codenet_9d3eca97cbff3433_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
void compute_blocked_weighted_gram(const double *data, const double *sample_weight, double *gram, int samples, int features, int block_size)
{
    if (samples <= 0 || features <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 8;
    }

    for (int i = 0; i < features; ++i) {
        double *g_row = gram + i * features;
        for (int j = 0; j < features; ++j) {
            g_row[j] = 0.0;
        }
    }

    for (int bi = 0; bi < features; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > features) {
            i_end = features;
        }

        for (int bj = bi; bj < features; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > features) {
                j_end = features;
            }

            for (int s = 0; s < samples; ++s) {
                const double *row = data + s * features;
                double w = sample_weight ? sample_weight[s] : 1.0;

                for (int i = bi; i < i_end; ++i) {
                    double xi = row[i] * w;
                    double *g_row = gram + i * features;

                    for (int j = bj; j < j_end; ++j) {
                        g_row[j] += xi * row[j];
                    }
                }
            }
        }
    }

    for (int i = 0; i < features; ++i) {
        for (int j = i + 1; j < features; ++j) {
            gram[j * features + i] = gram[i * features + j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_blocked_weighted_gram(const double *data, const double *sample_weight, double *gram, int samples, int features, int block_size)
{
    if (samples <= 0 || features <= 0) {
        return;
    }

    if (block_size <= 0) {
        block_size = 8;
    }

    for (int i = 0; i < features; ++i) {
        double *g_row = gram + i * features;
        for (int j = 0; j < features; ++j) {
            g_row[j] = 0.0;
        }
    }

    for (int bi = 0; bi < features; bi += block_size) {
        int i_end = bi + block_size;
        if (i_end > features) {
            i_end = features;
        }

        for (int bj = bi; bj < features; bj += block_size) {
            int j_end = bj + block_size;
            if (j_end > features) {
                j_end = features;
            }

            for (int s = 0; s < samples; ++s) {
                const double *row = data + s * features;
                double w = sample_weight ? sample_weight[s] : 1.0;

                for (int i = bi; i < i_end; ++i) {
                    double xi = row[i] * w;
                    double *g_row = gram + i * features;

                    int j = bj;
                    if (j < i) {
                        j = i;
                    }
                    while (j < j_end) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - j));
                        vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row + j, vl);
                        vfloat64m1_t vg = __riscv_vle64_v_f64m1(g_row + j, vl);
                        vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vrow, xi, vl);
                        vfloat64m1_t vout = __riscv_vfadd_vv_f64m1(vg, vprod, vl);
                        __riscv_vse64_v_f64m1(g_row + j, vout, vl);

                        j += (int)vl;
                    }
                }
            }
        }
    }

    for (int i = 0; i < features; ++i) {
        for (int j = i + 1; j < features; ++j) {
            gram[j * features + i] = gram[i * features + j];
        }
    }
}
