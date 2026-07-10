/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6613
 * Dataset record id: teacher::codenet_012f71c92efb39f8_variant_b::grounded_direct_v1
 * sample_id: codenet_012f71c92efb39f8_variant_b
 * split: val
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
void periodic_tiled_matmul(const float *lhs, const float *rhs, float *out,
                           int rows, int inner, int cols, int row_step, int col_step) {
    if (!lhs || !rhs || !out || rows <= 0 || inner <= 0 || cols <= 0) {
        return;
    }

    if (row_step <= 0) {
        row_step = 1;
    }
    if (col_step <= 0) {
        col_step = 1;
    }

    int period_r = row_step;
    int period_c = col_step;
    while (period_r != period_c) {
        if (period_r < period_c) {
            period_r += row_step;
        } else {
            period_c += col_step;
        }
    }

    int tile = period_r;
    if (tile > rows) {
        tile = rows;
    }
    if (tile > inner) {
        tile = inner;
    }
    if (tile > cols) {
        tile = cols;
    }
    if (tile < 1) {
        tile = 1;
    }

    for (int i = 0; i < rows; ++i) {
        float *out_row = out + i * cols;
        for (int j = 0; j < cols; ++j) {
            out_row[j] = 0.0f;
        }
    }

    for (int ii = 0; ii < rows; ii += tile) {
        int i_end = ii + tile;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int kk = 0; kk < inner; kk += tile) {
            int k_end = kk + tile;
            if (k_end > inner) {
                k_end = inner;
            }

            for (int jj = 0; jj < cols; jj += tile) {
                int j_end = jj + tile;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (int i = ii; i < i_end; ++i) {
                    const float *lhs_row = lhs + i * inner;
                    float *out_row = out + i * cols;

                    for (int k = kk; k < k_end; ++k) {
                        float a = lhs_row[k];
                        const float *rhs_row = rhs + k * cols;
                        for (int j = jj; j < j_end; ++j) {
                            out_row[j] += a * rhs_row[j];
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void periodic_tiled_matmul(const float *lhs, const float *rhs, float *out, int rows, int inner, int cols, int row_step, int col_step)
{
    if (!lhs || !rhs || !out || rows <= 0 || inner <= 0 || cols <= 0) {
        return;
    }

    if (row_step <= 0) {
        row_step = 1;
    }
    if (col_step <= 0) {
        col_step = 1;
    }

    int period_r = row_step;
    int period_c = col_step;
    while (period_r != period_c) {
        if (period_r < period_c) {
            period_r += row_step;
        } else {
            period_c += col_step;
        }
    }

    int tile = period_r;
    if (tile > rows) {
        tile = rows;
    }
    if (tile > inner) {
        tile = inner;
    }
    if (tile > cols) {
        tile = cols;
    }
    if (tile < 1) {
        tile = 1;
    }

    for (int i = 0; i < rows; ++i) {
        float *out_row = out + i * cols;
        for (int j = 0; j < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(out_row + j, vzero, vl);
            j += (int)vl;
        }
    }

    for (int ii = 0; ii < rows; ii += tile) {
        int i_end = ii + tile;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int kk = 0; kk < inner; kk += tile) {
            int k_end = kk + tile;
            if (k_end > inner) {
                k_end = inner;
            }

            for (int jj = 0; jj < cols; jj += tile) {
                int j_end = jj + tile;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (int i = ii; i < i_end; ++i) {
                    const float *lhs_row = lhs + i * inner;
                    float *out_row = out + i * cols;

                    int j = jj;
                    while (j < j_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                        vfloat32m1_t vacc = __riscv_vle32_v_f32m1(out_row + j, vl);

                        for (int k = kk; k < k_end; ++k) {
                            float a = lhs_row[k];
                            const float *rhs_row = rhs + k * cols + j;
                            vfloat32m1_t vrhs = __riscv_vle32_v_f32m1(rhs_row, vl);
                            vacc = __riscv_vfmacc_vf_f32m1(vacc, a, vrhs, vl);
                        }

                        __riscv_vse32_v_f32m1(out_row + j, vacc, vl);
                        j += (int)vl;
                    }
                }
            }
        }
    }
}
