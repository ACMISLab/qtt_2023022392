/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4273
 * Dataset record id: teacher::codenet_a43b128924a3ef92_variant_b::grounded_direct_v1
 * sample_id: codenet_a43b128924a3ef92_variant_b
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
int partition_matrix_rows_by_neighborhood(int rows, int cols, float *matrix, int pivot_row) {
    if (rows <= 0 || cols <= 0 || matrix == 0) {
        return -1;
    }

    if (pivot_row < 0) {
        pivot_row = 0;
    } else if (pivot_row >= rows) {
        pivot_row = rows - 1;
    }

    float pivot_score = 0.0f;
    int col = 0;
    while (col < cols) {
        int block_end = col + 4;
        if (block_end > cols) {
            block_end = cols;
        }
        while (col < block_end) {
            int left_col = (col > 0) ? (col - 1) : col;
            int right_col = (col + 1 < cols) ? (col + 1) : col;
            pivot_score += matrix[pivot_row * cols + left_col];
            pivot_score += 2.0f * matrix[pivot_row * cols + col];
            pivot_score += matrix[pivot_row * cols + right_col];
            col++;
        }
    }

    int i = -1;
    int j = rows;

    while (1) {
        float score_i = 0.0f;
        do {
            i++;
            if (i >= rows) {
                break;
            }
            score_i = 0.0f;
            col = 0;
            while (col < cols) {
                int left_col = (col > 0) ? (col - 1) : col;
                int right_col = (col + 1 < cols) ? (col + 1) : col;
                score_i += matrix[i * cols + left_col];
                score_i += 2.0f * matrix[i * cols + col];
                score_i += matrix[i * cols + right_col];
                col++;
            }
        } while (i < rows && score_i < pivot_score);

        float score_j = 0.0f;
        do {
            j--;
            if (j < 0) {
                break;
            }
            score_j = 0.0f;
            col = 0;
            while (col < cols) {
                int left_col = (col > 0) ? (col - 1) : col;
                int right_col = (col + 1 < cols) ? (col + 1) : col;
                score_j += matrix[j * cols + left_col];
                score_j += 2.0f * matrix[j * cols + col];
                score_j += matrix[j * cols + right_col];
                col++;
            }
        } while (j >= 0 && score_j > pivot_score);

        if (i >= j) {
            break;
        }

        col = 0;
        while (col < cols) {
            int swap_end = col + 8;
            if (swap_end > cols) {
                swap_end = cols;
            }
            while (col < swap_end) {
                float tmp = matrix[i * cols + col];
                matrix[i * cols + col] = matrix[j * cols + col];
                matrix[j * cols + col] = tmp;
                col++;
            }
        }

        if (pivot_row == i) {
            pivot_row = j;
        } else if (pivot_row == j) {
            pivot_row = i;
        }
    }

    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_matrix_rows_by_neighborhood(int rows, int cols, float *matrix, int pivot_row)
{
    if (rows <= 0 || cols <= 0 || matrix == 0) {
        return -1;
    }

    if (pivot_row < 0) {
        pivot_row = 0;
    } else if (pivot_row >= rows) {
        pivot_row = rows - 1;
    }

    float pivot_score = 0.0f;
    {
        const float *rowp = matrix + pivot_row * cols;
        if (cols == 1) {
            pivot_score += rowp[0];
            pivot_score += 2.0f * rowp[0];
            pivot_score += rowp[0];
        } else {
            pivot_score += rowp[0];
            pivot_score += 2.0f * rowp[0];
            pivot_score += rowp[1];

            if (cols > 2) {
                size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
                vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

                int col = 1;
                while (col < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - col));
                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1(rowp + (col - 1), vl);
                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(rowp + col, vl);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1(rowp + (col + 1), vl);
                    vfloat32m1_t vterm =
                        __riscv_vfadd_vv_f32m1(vleft, __riscv_vfmul_vf_f32m1(vcenter, 2.0f, vl), vl);
                    vterm = __riscv_vfadd_vv_f32m1(vterm, vright, vl);

                    vacc = __riscv_vfadd_vv_f32m1(vacc, vterm, vl);
                    col += (int)vl;
                }

                vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                pivot_score += __riscv_vfmv_f_s_f32m1_f32(vsum);
            }

            pivot_score += rowp[cols - 2];
            pivot_score += 2.0f * rowp[cols - 1];
            pivot_score += rowp[cols - 1];
        }
    }

    int i = -1;
    int j = rows;

    while (1) {
        float score_i = 0.0f;
        do {
            i++;
            if (i >= rows) {
                break;
            }

            const float *rowp = matrix + i * cols;
            score_i = 0.0f;
            if (cols == 1) {
                score_i += rowp[0];
                score_i += 2.0f * rowp[0];
                score_i += rowp[0];
            } else {
                score_i += rowp[0];
                score_i += 2.0f * rowp[0];
                score_i += rowp[1];

                if (cols > 2) {
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
                    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

                    int col = 1;
                    while (col < cols - 1) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - col));
                        vfloat32m1_t vleft = __riscv_vle32_v_f32m1(rowp + (col - 1), vl);
                        vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(rowp + col, vl);
                        vfloat32m1_t vright = __riscv_vle32_v_f32m1(rowp + (col + 1), vl);
                        vfloat32m1_t vterm = __riscv_vfadd_vv_f32m1(
                            vleft, __riscv_vfmul_vf_f32m1(vcenter, 2.0f, vl), vl);
                        vterm = __riscv_vfadd_vv_f32m1(vterm, vright, vl);

                        vacc = __riscv_vfadd_vv_f32m1(vacc, vterm, vl);
                        col += (int)vl;
                    }

                    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                    score_i += __riscv_vfmv_f_s_f32m1_f32(vsum);
                }

                score_i += rowp[cols - 2];
                score_i += 2.0f * rowp[cols - 1];
                score_i += rowp[cols - 1];
            }
        } while (i < rows && score_i < pivot_score);

        float score_j = 0.0f;
        do {
            j--;
            if (j < 0) {
                break;
            }

            const float *rowp = matrix + j * cols;
            score_j = 0.0f;
            if (cols == 1) {
                score_j += rowp[0];
                score_j += 2.0f * rowp[0];
                score_j += rowp[0];
            } else {
                score_j += rowp[0];
                score_j += 2.0f * rowp[0];
                score_j += rowp[1];

                if (cols > 2) {
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
                    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

                    int col = 1;
                    while (col < cols - 1) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - col));
                        vfloat32m1_t vleft = __riscv_vle32_v_f32m1(rowp + (col - 1), vl);
                        vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(rowp + col, vl);
                        vfloat32m1_t vright = __riscv_vle32_v_f32m1(rowp + (col + 1), vl);
                        vfloat32m1_t vterm = __riscv_vfadd_vv_f32m1(
                            vleft, __riscv_vfmul_vf_f32m1(vcenter, 2.0f, vl), vl);
                        vterm = __riscv_vfadd_vv_f32m1(vterm, vright, vl);

                        vacc = __riscv_vfadd_vv_f32m1(vacc, vterm, vl);
                        col += (int)vl;
                    }

                    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                    vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
                    score_j += __riscv_vfmv_f_s_f32m1_f32(vsum);
                }

                score_j += rowp[cols - 2];
                score_j += 2.0f * rowp[cols - 1];
                score_j += rowp[cols - 1];
            }
        } while (j >= 0 && score_j > pivot_score);

        if (i >= j) {
            break;
        }

        int col = 0;
        float *row_i = matrix + i * cols;
        float *row_j = matrix + j * cols;
        while (col < cols) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(cols - col));
            vfloat32m1_t vi = __riscv_vle32_v_f32m1(row_i + col, vl);
            vfloat32m1_t vj = __riscv_vle32_v_f32m1(row_j + col, vl);
            __riscv_vse32_v_f32m1(row_i + col, vj, vl);
            __riscv_vse32_v_f32m1(row_j + col, vi, vl);
            col += (int)vl;
        }

        if (pivot_row == i) {
            pivot_row = j;
        } else if (pivot_row == j) {
            pivot_row = i;
        }
    }

    return j;
}
