/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0604
 * Dataset record id: teacher::codenet_164de33ccf621305_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_164de33ccf621305_variant_b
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
double smooth_block_matrix(int rows, int cols,
                           const double input[rows][cols],
                           double output[rows][cols],
                           int block_rows, int block_cols)
{
    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0.0;
    }

    double total = 0.0;

    for (int bi = 0; bi < rows; bi += block_rows) {
        int i_end = bi + block_rows;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_cols) {
            int j_end = bj + block_cols;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int up = (i > 0) ? (i - 1) : i;
                int down = (i + 1 < rows) ? (i + 1) : i;

                const double *row_up = input[up];
                const double *row_mid = input[i];
                const double *row_down = input[down];
                double *row_out = output[i];

                for (int j = bj; j < j_end; ++j) {
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < cols) ? (j + 1) : j;

                    double center = row_mid[j];
                    double axial = row_mid[left] + row_mid[right] + row_up[j] + row_down[j];
                    double diag = row_up[left] + row_up[right] + row_down[left] + row_down[right];

                    double v = center * 0.40 + axial * 0.10 + diag * 0.05;
                    row_out[j] = v;
                    total += v;
                }
            }
        }
    }

    return total / (double)(rows * cols);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double smooth_block_matrix(int rows, int cols, const double input[rows][cols], double output[rows][cols], int block_rows, int block_cols)
{
    if (rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return 0.0;
    }

    double total = 0.0;

    for (int bi = 0; bi < rows; bi += block_rows) {
        int i_end = bi + block_rows;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block_cols) {
            int j_end = bj + block_cols;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int up = (i > 0) ? (i - 1) : i;
                int down = (i + 1 < rows) ? (i + 1) : i;

                const double *row_up = input[up];
                const double *row_mid = input[i];
                const double *row_down = input[down];
                double *row_out = output[i];

                int j = bj;

                if (j < j_end && j == 0) {
                    int left = 0;
                    int right = (cols > 1) ? 1 : 0;

                    double center = row_mid[j];
                    double axial = row_mid[left] + row_mid[right] + row_up[j] + row_down[j];
                    double diag = row_up[left] + row_up[right] + row_down[left] + row_down[right];

                    double v = center * 0.40 + axial * 0.10 + diag * 0.05;
                    row_out[j] = v;
                    total += v;
                    ++j;
                }

                int vec_end = j_end;
                if (vec_end > cols - 1) {
                    vec_end = cols - 1;
                }

                while (j < vec_end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(vec_end - j));

                    vfloat64m1_t v_center = __riscv_vle64_v_f64m1(row_mid + j, vl);
                    vfloat64m1_t v_left = __riscv_vle64_v_f64m1(row_mid + j - 1, vl);
                    vfloat64m1_t v_right = __riscv_vle64_v_f64m1(row_mid + j + 1, vl);
                    vfloat64m1_t v_up = __riscv_vle64_v_f64m1(row_up + j, vl);
                    vfloat64m1_t v_down = __riscv_vle64_v_f64m1(row_down + j, vl);
                    vfloat64m1_t v_up_left = __riscv_vle64_v_f64m1(row_up + j - 1, vl);
                    vfloat64m1_t v_up_right = __riscv_vle64_v_f64m1(row_up + j + 1, vl);
                    vfloat64m1_t v_down_left = __riscv_vle64_v_f64m1(row_down + j - 1, vl);
                    vfloat64m1_t v_down_right = __riscv_vle64_v_f64m1(row_down + j + 1, vl);

                    vfloat64m1_t v_axial = __riscv_vfadd_vv_f64m1(v_left, v_right, vl);
                    v_axial = __riscv_vfadd_vv_f64m1(v_axial, v_up, vl);
                    v_axial = __riscv_vfadd_vv_f64m1(v_axial, v_down, vl);

                    vfloat64m1_t v_diag = __riscv_vfadd_vv_f64m1(v_up_left, v_up_right, vl);
                    v_diag = __riscv_vfadd_vv_f64m1(v_diag, v_down_left, vl);
                    v_diag = __riscv_vfadd_vv_f64m1(v_diag, v_down_right, vl);

                    vfloat64m1_t v_out = __riscv_vfmul_vf_f64m1(v_center, 0.40, vl);
                    v_out = __riscv_vfadd_vv_f64m1(v_out, __riscv_vfmul_vf_f64m1(v_axial, 0.10, vl), vl);
                    v_out = __riscv_vfadd_vv_f64m1(v_out, __riscv_vfmul_vf_f64m1(v_diag, 0.05, vl), vl);

                    __riscv_vse64_v_f64m1(row_out + j, v_out, vl);

                    vfloat64m1_t vtmp = v_out;
                    for (size_t t = 0; t < vl; ++t) {
                        total += __riscv_vfmv_f_s_f64m1_f64(vtmp);
                        vtmp = __riscv_vslidedown_vx_f64m1(vtmp, 1, vl);
                    }

                    j += (int)vl;
                }

                for (; j < j_end; ++j) {
                    int left = (j > 0) ? (j - 1) : j;
                    int right = (j + 1 < cols) ? (j + 1) : j;

                    double center = row_mid[j];
                    double axial = row_mid[left] + row_mid[right] + row_up[j] + row_down[j];
                    double diag = row_up[left] + row_up[right] + row_down[left] + row_down[right];

                    double v = center * 0.40 + axial * 0.10 + diag * 0.05;
                    row_out[j] = v;
                    total += v;
                }
            }
        }
    }

    return total / (double)(rows * cols);
}
