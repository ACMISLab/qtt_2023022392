/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4975
 * Dataset record id: teacher::codenet_c2cb3822cf4afbd7_variant_b::grounded_direct_v1
 * sample_id: codenet_c2cb3822cf4afbd7_variant_b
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
float blocked_matmul_neighbor_blend(
    int rows,
    int inner,
    int cols,
    const float left[rows][inner],
    const float right[inner][cols],
    float out[rows][cols],
    int block)
{
    int i, j, k, ii, jj, kk;
    float diag_sum = 0.0f;

    if (rows <= 0 || inner <= 0 || cols <= 0 || block <= 0) {
        return 0.0f;
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            out[i][j] = 0.0f;
        }
    }

    for (ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) i_end = rows;

        for (kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) k_end = inner;

            for (jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) j_end = cols;

                for (i = ii; i < i_end; ++i) {
                    for (k = kk; k < k_end; ++k) {
                        float a = left[i][k];
                        for (j = jj; j < j_end; ++j) {
                            out[i][j] += a * right[k][j];
                        }
                    }
                }
            }
        }
    }

    for (i = 1; i < rows - 1; ++i) {
        for (j = 1; j < cols - 1; ++j) {
            float cross = out[i - 1][j] + out[i + 1][j] + out[i][j - 1] + out[i][j + 1];
            out[i][j] = out[i][j] * 0.7f + cross * 0.075f;
        }
    }

    for (i = 0; i < rows; ++i) {
        int d = (i < cols) ? i : (cols - 1);
        diag_sum += out[i][d];
    }

    return diag_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float blocked_matmul_neighbor_blend(int rows, int inner, int cols, const float left[rows][inner], const float right[inner][cols], float out[rows][cols], int block)
{
    int i, j, k, ii, jj, kk;
    float diag_sum = 0.0f;

    if (rows <= 0 || inner <= 0 || cols <= 0 || block <= 0) {
        return 0.0f;
    }

    for (i = 0; i < rows; ++i) {
        for (j = 0; j < cols; ++j) {
            out[i][j] = 0.0f;
        }
    }

    for (ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) i_end = rows;

        for (kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) k_end = inner;

            for (jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) j_end = cols;

                for (i = ii; i < i_end; ++i) {
                    j = jj;
                    while (j < j_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                        vfloat32m1_t vacc = __riscv_vle32_v_f32m1(&out[i][j], vl);
                        for (k = kk; k < k_end; ++k) {
                            float a = left[i][k];
                            vfloat32m1_t vb = __riscv_vle32_v_f32m1(&right[k][j], vl);
                            vacc = __riscv_vfmacc_vf_f32m1(vacc, a, vb, vl);
                        }
                        __riscv_vse32_v_f32m1(&out[i][j], vacc, vl);
                        j += (int)vl;
                    }
                }
            }
        }
    }

    for (i = 1; i < rows - 1; ++i) {
        for (j = 1; j < cols - 1; ++j) {
            float cross = out[i - 1][j] + out[i + 1][j] + out[i][j - 1] + out[i][j + 1];
            out[i][j] = out[i][j] * 0.7f + cross * 0.075f;
        }
    }

    for (i = 0; i < rows; ++i) {
        int d = (i < cols) ? i : (cols - 1);
        diag_sum += out[i][d];
    }

    return diag_sum;
}
