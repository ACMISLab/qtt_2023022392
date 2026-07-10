/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4098
 * Dataset record id: teacher::codenet_9d6ad5bcf7c028b7_variant_b::grounded_direct_v1
 * sample_id: codenet_9d6ad5bcf7c028b7_variant_b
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
void blocked_matmul(int rows, int inner, int cols, int tile,
                    const double a[rows][inner],
                    const double b[inner][cols],
                    double c[rows][cols]) {
    if (tile < 1) {
        tile = 16;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            c[i][j] = 0.0;
        }
    }

    for (int ii = 0; ii < rows; ii += tile) {
        int i_end = ii + tile;
        if (i_end > rows) i_end = rows;

        for (int kk = 0; kk < inner; kk += tile) {
            int k_end = kk + tile;
            if (k_end > inner) k_end = inner;

            for (int jj = 0; jj < cols; jj += tile) {
                int j_end = jj + tile;
                if (j_end > cols) j_end = cols;

                for (int i = ii; i < i_end; ++i) {
                    for (int k = kk; k < k_end; ++k) {
                        double a_ik = a[i][k];
                        for (int j = jj; j < j_end; ++j) {
                            c[i][j] += a_ik * b[k][j];
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matmul(int rows, int inner, int cols, int tile, const double a[rows][inner], const double b[inner][cols], double c[rows][cols])
{
    if (tile < 1) {
        tile = 16;
    }

    for (int i = 0; i < rows; ++i) {
        double *crow = c[i];
        for (int j = 0; j < cols;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - j));
            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
            __riscv_vse64_v_f64m1(crow + j, vzero, vl);
            j += (int)vl;
        }
    }

    for (int ii = 0; ii < rows; ii += tile) {
        int i_end = ii + tile;
        if (i_end > rows) i_end = rows;

        for (int kk = 0; kk < inner; kk += tile) {
            int k_end = kk + tile;
            if (k_end > inner) k_end = inner;

            for (int jj = 0; jj < cols; jj += tile) {
                int j_end = jj + tile;
                if (j_end > cols) j_end = cols;

                for (int i = ii; i < i_end; ++i) {
                    double *crow = c[i];
                    for (int k = kk; k < k_end; ++k) {
                        const double a_ik = a[i][k];
                        const double *brow = b[k];

                        for (int j = jj; j < j_end;) {
                            size_t vl = __riscv_vsetvl_e64m1((size_t)(j_end - j));
                            vfloat64m1_t vc = __riscv_vle64_v_f64m1(crow + j, vl);
                            vfloat64m1_t vb = __riscv_vle64_v_f64m1(brow + j, vl);
                            vc = __riscv_vfmacc_vf_f64m1(vc, a_ik, vb, vl);
                            __riscv_vse64_v_f64m1(crow + j, vc, vl);
                            j += (int)vl;
                        }
                    }
                }
            }
        }
    }
}
