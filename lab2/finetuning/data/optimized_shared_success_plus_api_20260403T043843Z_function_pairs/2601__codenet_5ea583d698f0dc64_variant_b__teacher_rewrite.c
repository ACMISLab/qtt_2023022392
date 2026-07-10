/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2601
 * Dataset record id: teacher::codenet_5ea583d698f0dc64_variant_b::grounded_direct_v1
 * sample_id: codenet_5ea583d698f0dc64_variant_b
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
int locate_min_block_energy(const float *x,
                            int rows,
                            int cols,
                            int stride,
                            int block_rows,
                            int block_cols,
                            int *min_row,
                            int *min_col,
                            float *min_energy) {
    if (!x || !min_row || !min_col || !min_energy) return -1;
    if (rows <= 0 || cols <= 0 || stride < cols) return -1;
    if (block_rows <= 0 || block_cols <= 0) return -1;
    if (block_rows > rows || block_cols > cols) return -1;

    int found = 0;
    float best = 0.0f;

    for (int r = 0; r <= rows - block_rows; ++r) {
        for (int c = 0; c <= cols - block_cols; ++c) {
            float sum = 0.0f;
            for (int br = 0; br < block_rows; ++br) {
                const float *row_ptr = x + (r + br) * stride + c;
                for (int bc = 0; bc < block_cols; ++bc) {
                    sum += row_ptr[bc];
                }
            }

            if (!found || sum < best) {
                found = 1;
                best = sum;
                *min_row = r;
                *min_col = c;
            }
        }
    }

    *min_energy = best;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_min_block_energy(const float *x, int rows, int cols, int stride, int block_rows, int block_cols, int *min_row, int *min_col, float *min_energy)
{
    if (!x || !min_row || !min_col || !min_energy) return -1;
    if (rows <= 0 || cols <= 0 || stride < cols) return -1;
    if (block_rows <= 0 || block_cols <= 0) return -1;
    if (block_rows > rows || block_cols > cols) return -1;

    int found = 0;
    float best = 0.0f;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_cols);

    for (int r = 0; r <= rows - block_rows; ++r) {
        for (int c = 0; c <= cols - block_cols; ++c) {
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            for (int br = 0; br < block_rows; ++br) {
                const float *row_ptr = x + (r + br) * stride + c;
                int bc = 0;
                while (bc < block_cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_cols - bc));
                    vfloat32m1_t vx = __riscv_vle32_v_f32m1(row_ptr + bc, vl);
                    vacc = __riscv_vfadd_vv_f32m1(vacc, vx, vl);
                    bc += (int)vl;
                }
            }

            size_t vlred = __riscv_vsetvl_e32m1(vlmax);
            vfloat32m1_t v_red =
                __riscv_vfredosum_vs_f32m1_f32m1(vacc, __riscv_vfmv_v_f_f32m1(0.0f, vlred), vlred);
            float sum = __riscv_vfmv_f_s_f32m1_f32(v_red);

            if (!found || sum < best) {
                found = 1;
                best = sum;
                *min_row = r;
                *min_col = c;
            }
        }
    }

    *min_energy = best;
    return 0;
}
