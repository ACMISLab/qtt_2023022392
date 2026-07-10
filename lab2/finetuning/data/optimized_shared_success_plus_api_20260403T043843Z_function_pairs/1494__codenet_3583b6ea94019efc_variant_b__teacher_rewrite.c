/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1494
 * Dataset record id: teacher::codenet_3583b6ea94019efc_variant_b::grounded_direct_v1
 * sample_id: codenet_3583b6ea94019efc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int build_block_rise_frontier(const float *matrix, int rows, int cols,
                              int block_h, int block_w,
                              float *block_avg, unsigned char *frontier_mask) {
    if (!matrix || !block_avg || !frontier_mask) return 0;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;

    int out_rows = rows / block_h;
    int out_cols = cols / block_w;
    if (out_rows <= 0 || out_cols <= 0) return 0;

    int block_area = block_h * block_w;

    for (int br = 0; br < out_rows; ++br) {
        float best = 0.0f;
        int has_best = 0;
        int frontier = 0;

        for (int bc = 0; bc < out_cols; ++bc) {
            float sum = 0.0f;
            int row0 = br * block_h;
            int col0 = bc * block_w;

            for (int r = 0; r < block_h; ++r) {
                int base = (row0 + r) * cols + col0;
                for (int c = 0; c < block_w; ++c) {
                    sum += matrix[base + c];
                }
            }

            float avg = sum / (float)block_area;
            block_avg[br * out_cols + bc] = avg;

            if (!has_best || best < avg) {
                best = avg;
                has_best = 1;
                frontier = bc + 1;
            }
        }

        for (int bc = 0; bc < out_cols; ++bc) {
            frontier_mask[br * out_cols + bc] = (unsigned char)(bc < frontier ? '>' : 0);
        }
    }

    return out_rows * out_cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_rise_frontier(const float *matrix, int rows, int cols, int block_h, int block_w, float *block_avg, unsigned char *frontier_mask)
{
    if (!matrix || !block_avg || !frontier_mask) return 0;
    if (rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) return 0;

    int out_rows = rows / block_h;
    int out_cols = cols / block_w;
    if (out_rows <= 0 || out_cols <= 0) return 0;

    int block_area = block_h * block_w;

    for (int br = 0; br < out_rows; ++br) {
        float best = 0.0f;
        int has_best = 0;
        int frontier = 0;
        int row0 = br * block_h;

        for (int bc = 0; bc < out_cols; ++bc) {
            int col0 = bc * block_w;

            size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            for (int off = 0; off < block_w; off += (int)vlmax) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - off));
                for (int r = 0; r < block_h; ++r) {
                    const float *rowp = matrix + (ptrdiff_t)(row0 + r) * (ptrdiff_t)cols + col0 + off;
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(rowp, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
                }
            }

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float sum = 0.0f;
            __riscv_vse32_v_f32m1(&sum, vred, (size_t)1);

            float avg = sum / (float)block_area;
            block_avg[br * out_cols + bc] = avg;

            if (!has_best || best < avg) {
                best = avg;
                has_best = 1;
                frontier = bc + 1;
            }
        }

        for (int bc = 0; bc < out_cols; ++bc) {
            frontier_mask[br * out_cols + bc] = (unsigned char)(bc < frontier ? '>' : 0);
        }
    }

    return out_rows * out_cols;
}
