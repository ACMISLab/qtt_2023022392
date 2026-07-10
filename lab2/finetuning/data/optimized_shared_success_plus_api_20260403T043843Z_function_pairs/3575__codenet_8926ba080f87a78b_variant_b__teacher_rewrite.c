/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3575
 * Dataset record id: teacher::codenet_8926ba080f87a78b_variant_b::grounded_direct_v1
 * sample_id: codenet_8926ba080f87a78b_variant_b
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
double compute_avg_min_squared_distance_blocked(const double *samples, int num_rows, int num_cols, int block_size, double *distance_matrix) {
    if (samples == 0 || distance_matrix == 0 || num_rows <= 1 || num_cols <= 0) {
        return 0.0;
    }
    if (block_size <= 0) {
        block_size = 16;
    }

    double sum_min = 0.0;
    for (int i = 0; i < num_rows; ++i) {
        int row_off = i * num_rows;
        const double *row_i = samples + i * num_cols;
        distance_matrix[row_off + i] = 0.0;

        double min_dist = 1.0e300;
        for (int jb = 0; jb < num_rows; jb += block_size) {
            int j_end = jb + block_size;
            if (j_end > num_rows) {
                j_end = num_rows;
            }

            for (int j = jb; j < j_end; ++j) {
                if (j == i) {
                    continue;
                }

                const double *row_j = samples + j * num_cols;
                double acc = 0.0;
                for (int k = 0; k < num_cols; ++k) {
                    double diff = row_i[k] - row_j[k];
                    acc += diff * diff;
                }

                distance_matrix[row_off + j] = acc;
                if (acc < min_dist) {
                    min_dist = acc;
                }
            }
        }

        if (min_dist < 1.0e299) {
            sum_min += min_dist;
        }
    }

    return sum_min / (double)num_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double compute_avg_min_squared_distance_blocked(const double *samples, int num_rows, int num_cols, int block_size, double *distance_matrix)
{
    if (samples == 0 || distance_matrix == 0 || num_rows <= 1 || num_cols <= 0) {
        return 0.0;
    }
    if (block_size <= 0) {
        block_size = 16;
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)num_cols);
    double sum_min = 0.0;

    for (int i = 0; i < num_rows; ++i) {
        int row_off = i * num_rows;
        const double *row_i = samples + (int)((long long)i * (long long)num_cols);
        distance_matrix[row_off + i] = 0.0;

        double min_dist = 1.0e300;

        for (int jb = 0; jb < num_rows; jb += block_size) {
            int j_end = jb + block_size;
            if (j_end > num_rows) {
                j_end = num_rows;
            }

            for (int j = jb; j < j_end; ++j) {
                if (j == i) {
                    continue;
                }

                const double *row_j = samples + (int)((long long)j * (long long)num_cols);
                double acc = 0.0;

                size_t k = 0;
                vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
                while (k < (size_t)num_cols) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)num_cols - k);
                    vfloat64m1_t vi = __riscv_vle64_v_f64m1(row_i + k, vl);
                    vfloat64m1_t vj = __riscv_vle64_v_f64m1(row_j + k, vl);
                    vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vi, vj, vl);
                    vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
                    vsum = __riscv_vfadd_vv_f64m1(vsum, vsq, vl);
                    k += vl;
                }
                vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
                vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
                acc = __riscv_vfmv_f_s_f64m1_f64(vred);

                distance_matrix[row_off + j] = acc;
                if (acc < min_dist) {
                    min_dist = acc;
                }
            }
        }

        if (min_dist < 1.0e299) {
            sum_min += min_dist;
        }
    }

    return sum_min / (double)num_rows;
}
