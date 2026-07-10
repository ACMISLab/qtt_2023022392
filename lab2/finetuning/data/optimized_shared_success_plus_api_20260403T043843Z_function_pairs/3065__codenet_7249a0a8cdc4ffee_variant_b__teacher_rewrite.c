/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3065
 * Dataset record id: teacher::codenet_7249a0a8cdc4ffee_variant_b::grounded_direct_v1
 * sample_id: codenet_7249a0a8cdc4ffee_variant_b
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
void compute_blockwise_distance_response(const double *weights,
                                         const double *sample,
                                         int rows,
                                         int cols,
                                         int num_features,
                                         int block_size,
                                         double *distance_map,
                                         double *response_map)
{
    if (!weights || !sample || !distance_map || !response_map) {
        return;
    }
    if (rows <= 0 || cols <= 0 || num_features <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    for (int r = 0; r < rows; ++r) {
        int row_offset = r * cols;
        for (int c = 0; c < cols; ++c) {
            int base = (row_offset + c) * num_features;
            double sum = 0.0;
            for (int k = 0; k < num_features; ++k) {
                double diff = weights[base + k] - sample[k];
                sum += diff * diff;
            }
            distance_map[row_offset + c] = sum;
        }
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            double block_sum = 0.0;
            int count = 0;
            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    block_sum += distance_map[row_offset + c];
                    ++count;
                }
            }

            double block_mean = count > 0 ? block_sum / (double)count : 0.0;
            for (int r = br; r < r_end; ++r) {
                int row_offset = r * cols;
                for (int c = bc; c < c_end; ++c) {
                    int idx = row_offset + c;
                    double centered = distance_map[idx] - block_mean;
                    response_map[idx] = centered >= 0.0 ? centered : -0.5 * centered;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_blockwise_distance_response(const double *weights, const double *sample, int rows, int cols, int num_features, int block_size, double *distance_map, double *response_map)
{
    if (!weights || !sample || !distance_map || !response_map) {
        return;
    }
    if (rows <= 0 || cols <= 0 || num_features <= 0) {
        return;
    }
    if (block_size <= 0) {
        block_size = 1;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int row_offset = r * cols;
        for (int c = 0; c < cols; ++c) {
            const double *w = weights + ((size_t)(row_offset + c) * (size_t)num_features);
            vfloat64m1_t vsum = vzero;
            int k = 0;

            for (; k + (int)vlmax <= num_features; k += (int)vlmax) {
                vfloat64m1_t vw = __riscv_vle64_v_f64m1(w + k, vlmax);
                vfloat64m1_t vs = __riscv_vle64_v_f64m1(sample + k, vlmax);
                vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vw, vs, vlmax);
                vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vlmax);
                vsum = __riscv_vfadd_vv_f64m1(vsum, vsq, vlmax);
            }

            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
            double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
            for (; k < num_features; ++k) {
                double diff = w[k] - sample[k];
                sum += diff * diff;
            }
            distance_map[row_offset + c] = sum;
        }
    }

    for (int br = 0; br < rows; br += block_size) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_size) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            int block_rows = r_end - br;
            int block_cols = c_end - bc;
            int count = block_rows * block_cols;

            vfloat64m1_t vblock_sum = vzero;
            double tail_sum = 0.0;
            for (int r = br; r < r_end; ++r) {
                const double *row_ptr = distance_map + (size_t)r * (size_t)cols + (size_t)bc;
                int cc = 0;
                for (; cc + (int)vlmax <= block_cols; cc += (int)vlmax) {
                    vfloat64m1_t vd = __riscv_vle64_v_f64m1(row_ptr + cc, vlmax);
                    vblock_sum = __riscv_vfadd_vv_f64m1(vblock_sum, vd, vlmax);
                }
                for (; cc < block_cols; ++cc) {
                    tail_sum += row_ptr[cc];
                }
            }

            vfloat64m1_t vbred = __riscv_vfredusum_vs_f64m1_f64m1(vblock_sum, vzero, vlmax);
            double block_sum = __riscv_vfmv_f_s_f64m1_f64(vbred) + tail_sum;
            double block_mean = count > 0 ? block_sum / (double)count : 0.0;

            for (int r = br; r < r_end; ++r) {
                size_t row_offset = (size_t)r * (size_t)cols;
                const double *row_ptr = distance_map + row_offset + (size_t)bc;
                double *out_ptr = response_map + row_offset + (size_t)bc;
                int cc = 0;
                while (cc < block_cols) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(block_cols - cc));
                    vfloat64m1_t vd = __riscv_vle64_v_f64m1(row_ptr + cc, vl);
                    vfloat64m1_t vcenter = __riscv_vfadd_vf_f64m1(vd, -block_mean, vl);
                    vfloat64m1_t vpos = __riscv_vfmax_vf_f64m1(vcenter, 0.0, vl);
                    vfloat64m1_t vneg = __riscv_vfmin_vf_f64m1(vcenter, 0.0, vl);
                    vfloat64m1_t vneg_scaled = __riscv_vfmul_vf_f64m1(vneg, -0.5, vl);
                    vfloat64m1_t vout = __riscv_vfadd_vv_f64m1(vpos, vneg_scaled, vl);
                    __riscv_vse64_v_f64m1(out_ptr + cc, vout, vl);
                    cc += (int)vl;
                }
            }
        }
    }
}
