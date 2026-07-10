/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1416
 * Dataset record id: teacher::codenet_32c22e8eec7bc4dc_variant_b::grounded_direct_v1
 * sample_id: codenet_32c22e8eec7bc4dc_variant_b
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
void blocked_gram_with_identity(
    int rows,
    int cols,
    int block,
    const float x[rows][cols],
    float g[cols][cols],
    float lambda
) {
    int bs = block > 0 ? block : 16;

    for (int i = 0; i < cols; ++i) {
        for (int j = 0; j < cols; ++j) {
            g[i][j] = 0.0f;
        }
    }

    for (int kk = 0; kk < rows; kk += bs) {
        int kend = kk + bs;
        if (kend > rows) {
            kend = rows;
        }

        for (int ii = 0; ii < cols; ii += bs) {
            int iend = ii + bs;
            if (iend > cols) {
                iend = cols;
            }

            for (int jj = 0; jj < cols; jj += bs) {
                int jend = jj + bs;
                if (jend > cols) {
                    jend = cols;
                }

                for (int k = kk; k < kend; ++k) {
                    for (int i = ii; i < iend; ++i) {
                        float xi = x[k][i];
                        float *gi = g[i];
                        for (int j = jj; j < jend; ++j) {
                            gi[j] += xi * x[k][j];
                        }
                    }
                }
            }
        }
    }

    for (int d = 0; d < cols; ++d) {
        g[d][d] += lambda;
    }

    for (int i = 0; i < cols; ++i) {
        for (int j = i + 1; j < cols; ++j) {
            float s = 0.5f * (g[i][j] + g[j][i]);
            g[i][j] = s;
            g[j][i] = s;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_gram_with_identity(int rows, int cols, int block, const float x[rows][cols], float g[cols][cols], float lambda)
{
    int bs = block > 0 ? block : 16;

    for (int i = 0; i < cols; ++i) {
        float *gi = g[i];
        for (int j = 0; j < cols; ++j) {
            gi[j] = 0.0f;
        }
    }

    for (int kk = 0; kk < rows; kk += bs) {
        int kend = kk + bs;
        if (kend > rows) kend = rows;

        for (int ii = 0; ii < cols; ii += bs) {
            int iend = ii + bs;
            if (iend > cols) iend = cols;

            for (int jj = 0; jj < cols; jj += bs) {
                int jend = jj + bs;
                if (jend > cols) jend = cols;

                for (int i = ii; i < iend; ++i) {
                    float *gi = g[i];

                    int j = jj;
                    while (j < jend) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(jend - j));
                        vfloat32m1_t acc = __riscv_vle32_v_f32m1(&gi[j], vl);

                        for (int k = kk; k < kend; ++k) {
                            const float *xk = x[k];
                            float xi = xk[i];
                            vfloat32m1_t xvj = __riscv_vle32_v_f32m1(&xk[j], vl);
                            acc = __riscv_vfmacc_vf_f32m1(acc, xi, xvj, vl);
                        }

                        __riscv_vse32_v_f32m1(&gi[j], acc, vl);
                        j += (int)vl;
                    }
                }
            }
        }
    }

    for (int d = 0; d < cols; ++d) {
        g[d][d] += lambda;
    }

    for (int i = 0; i < cols; ++i) {
        for (int j = i + 1; j < cols; ++j) {
            float s = 0.5f * (g[i][j] + g[j][i]);
            g[i][j] = s;
            g[j][i] = s;
        }
    }
}
