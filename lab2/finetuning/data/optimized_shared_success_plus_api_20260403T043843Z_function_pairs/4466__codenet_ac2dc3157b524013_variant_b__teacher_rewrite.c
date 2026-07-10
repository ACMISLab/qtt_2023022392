/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4466
 * Dataset record id: teacher::codenet_ac2dc3157b524013_variant_b::grounded_direct_v1
 * sample_id: codenet_ac2dc3157b524013_variant_b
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
void blocked_matmul_accumulate(const double *mat1, const double *mat2, double *mat3, int rows, int inner, int cols, int block) {
    if (mat1 == 0 || mat2 == 0 || mat3 == 0 || rows <= 0 || inner <= 0 || cols <= 0) {
        return;
    }
    if (block <= 0) {
        block = 16;
    }

    for (int i = 0; i < rows; ++i) {
        double *c_row = mat3 + i * cols;
        for (int j = 0; j < cols; ++j) {
            c_row[j] = 0.0;
        }
    }

    for (int ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) {
                k_end = inner;
            }

            for (int jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (int i = ii; i < i_end; ++i) {
                    const double *a_row = mat1 + i * inner;
                    double *c_row = mat3 + i * cols;

                    for (int k = kk; k < k_end; ++k) {
                        double a_val = a_row[k];
                        const double *b_row = mat2 + k * cols;

                        for (int j = jj; j < j_end; ++j) {
                            c_row[j] += a_val * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matmul_accumulate(const double *mat1, const double *mat2, double *mat3, int rows, int inner, int cols, int block)
{
    if (mat1 == 0 || mat2 == 0 || mat3 == 0 || rows <= 0 || inner <= 0 || cols <= 0) {
        return;
    }
    if (block <= 0) {
        block = 16;
    }

    for (int i = 0; i < rows; ++i) {
        double *c_row = mat3 + (long)i * cols;
        for (int j = 0; j < cols; ++j) {
            c_row[j] = 0.0;
        }
    }

    for (int ii = 0; ii < rows; ii += block) {
        int i_end = ii + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int kk = 0; kk < inner; kk += block) {
            int k_end = kk + block;
            if (k_end > inner) {
                k_end = inner;
            }

            for (int jj = 0; jj < cols; jj += block) {
                int j_end = jj + block;
                if (j_end > cols) {
                    j_end = cols;
                }

                for (int i = ii; i < i_end; ++i) {
                    const double *a_row = mat1 + (long)i * inner;
                    double *c_row = mat3 + (long)i * cols;

                    int j = jj;
                    while (j < j_end) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - j));
                        vfloat64m1_t c_vec = __riscv_vle64_v_f64m1(c_row + j, vl);

                        for (int k = kk; k < k_end; ++k) {
                            double a_val = a_row[k];
                            const double *b_row = mat2 + (long)k * cols;
                            vfloat64m1_t b_vec = __riscv_vle64_v_f64m1(b_row + j, vl);
                            c_vec = __riscv_vfmacc_vf_f64m1(c_vec, a_val, b_vec, vl);
                        }

                        __riscv_vse64_v_f64m1(c_row + j, c_vec, vl);
                        j += (int)vl;
                    }
                }
            }
        }
    }
}
