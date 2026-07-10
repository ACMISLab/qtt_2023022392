/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5265
 * Dataset record id: teacher::codenet_d152c08517b56f58_variant_b::grounded_direct_v1
 * sample_id: codenet_d152c08517b56f58_variant_b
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
void reorder_rows_by_block_neighborhood(float *matrix, int rows, int cols, int block_cols)
{
    int pass, r, bc, c;

    if (!matrix || rows <= 1 || cols <= 0) {
        return;
    }
    if (block_cols < 1) {
        block_cols = 1;
    }

    for (pass = 0; pass < rows - 1; ++pass) {
        for (r = 0; r < rows - pass - 1; ++r) {
            float score_a = 0.0f;
            float score_b = 0.0f;

            for (bc = 0; bc < cols; bc += block_cols) {
                int block_end = bc + block_cols;
                if (block_end > cols) {
                    block_end = cols;
                }

                for (c = bc; c < block_end; ++c) {
                    int left = (c > 0) ? (c - 1) : c;
                    int right = (c + 1 < cols) ? (c + 1) : c;

                    float a_l = matrix[r * cols + left];
                    float a_c = matrix[r * cols + c];
                    float a_r = matrix[r * cols + right];

                    float b_l = matrix[(r + 1) * cols + left];
                    float b_c = matrix[(r + 1) * cols + c];
                    float b_r = matrix[(r + 1) * cols + right];

                    score_a += a_l + 2.0f * a_c + a_r;
                    score_b += b_l + 2.0f * b_c + b_r;
                }
            }

            if (score_a > score_b) {
                for (c = 0; c < cols; ++c) {
                    float tmp = matrix[r * cols + c];
                    matrix[r * cols + c] = matrix[(r + 1) * cols + c];
                    matrix[(r + 1) * cols + c] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_rows_by_block_neighborhood(float *matrix, int rows, int cols, int block_cols)
{
    if (!matrix || rows <= 1 || cols <= 0) {
        return;
    }
    if (block_cols < 1) {
        block_cols = 1;
    }

    for (int pass = 0; pass < rows - 1; ++pass) {
        for (int r = 0; r < rows - pass - 1; ++r) {
            float *row_a = matrix + (size_t)r * (size_t)cols;
            float *row_b = matrix + (size_t)(r + 1) * (size_t)cols;
            float score_a = 0.0f;
            float score_b = 0.0f;

            if (cols == 1) {
                score_a = row_a[0] * 4.0f;
                score_b = row_b[0] * 4.0f;
            } else {
                score_a = row_a[0] * 3.0f + row_a[1] + row_a[cols - 2] + row_a[cols - 1] * 3.0f;
                score_b = row_b[0] * 3.0f + row_b[1] + row_b[cols - 2] + row_b[cols - 1] * 3.0f;

                if (cols > 2) {
                    int c = 1;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
                    vfloat32m1_t vsum_a = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                    vfloat32m1_t vsum_b = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

                    while (c < cols - 1) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                        vfloat32m1_t a_l = __riscv_vle32_v_f32m1(row_a + c - 1, vl);
                        vfloat32m1_t a_c = __riscv_vle32_v_f32m1(row_a + c, vl);
                        vfloat32m1_t a_r = __riscv_vle32_v_f32m1(row_a + c + 1, vl);
                        vfloat32m1_t a_term = __riscv_vfadd_vv_f32m1(a_l, a_r, vl);
                        a_term = __riscv_vfadd_vv_f32m1(a_term, __riscv_vfmul_vf_f32m1(a_c, 2.0f, vl), vl);
                        vsum_a = __riscv_vfadd_vv_f32m1(vsum_a, a_term, vl);

                        vfloat32m1_t b_l = __riscv_vle32_v_f32m1(row_b + c - 1, vl);
                        vfloat32m1_t b_c = __riscv_vle32_v_f32m1(row_b + c, vl);
                        vfloat32m1_t b_r = __riscv_vle32_v_f32m1(row_b + c + 1, vl);
                        vfloat32m1_t b_term = __riscv_vfadd_vv_f32m1(b_l, b_r, vl);
                        b_term = __riscv_vfadd_vv_f32m1(b_term, __riscv_vfmul_vf_f32m1(b_c, 2.0f, vl), vl);
                        vsum_b = __riscv_vfadd_vv_f32m1(vsum_b, b_term, vl);

                        c += (int)vl;
                    }

                    vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
                    vfloat32m1_t red_a = __riscv_vfredusum_vs_f32m1_f32m1(vsum_a, v0, vlmax);
                    vfloat32m1_t red_b = __riscv_vfredusum_vs_f32m1_f32m1(vsum_b, v0, vlmax);
                    score_a += __riscv_vfmv_f_s_f32m1_f32(red_a);
                    score_b += __riscv_vfmv_f_s_f32m1_f32(red_b);
                }
            }

            if (score_a > score_b) {
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vfloat32m1_t va = __riscv_vle32_v_f32m1(row_a + c, vl);
                    vfloat32m1_t vb = __riscv_vle32_v_f32m1(row_b + c, vl);
                    __riscv_vse32_v_f32m1(row_a + c, vb, vl);
                    __riscv_vse32_v_f32m1(row_b + c, va, vl);
                    c += (int)vl;
                }
            }
        }
    }
}
