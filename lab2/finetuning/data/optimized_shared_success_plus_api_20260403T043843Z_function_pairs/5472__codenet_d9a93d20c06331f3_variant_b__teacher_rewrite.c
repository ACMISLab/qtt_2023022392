/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5472
 * Dataset record id: teacher::codenet_d9a93d20c06331f3_variant_b::grounded_direct_v1
 * sample_id: codenet_d9a93d20c06331f3_variant_b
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
void sort_rows_by_neighborhood_contrast(int rows, int cols, float matrix[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    float score[rows];
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        if (cols == 1) {
            acc = matrix[r][0] < 0.0f ? -matrix[r][0] : matrix[r][0];
        } else {
            for (int c = 1; c + 1 < cols; ++c) {
                float left = matrix[r][c - 1];
                float mid = matrix[r][c];
                float right = matrix[r][c + 1];
                float lap = (left + right) - 2.0f * mid;
                acc += (lap < 0.0f) ? -lap : lap;
            }
        }
        score[r] = acc;
    }

    for (int gap = rows / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < rows; ++i) {
            float tmp_score = score[i];
            float tmp_row[cols];
            for (int c = 0; c < cols; ++c) {
                tmp_row[c] = matrix[i][c];
            }

            int j;
            for (j = i; j >= gap && score[j - gap] < tmp_score; j -= gap) {
                score[j] = score[j - gap];
                for (int c = 0; c < cols; ++c) {
                    matrix[j][c] = matrix[j - gap][c];
                }
            }

            score[j] = tmp_score;
            for (int c = 0; c < cols; ++c) {
                matrix[j][c] = tmp_row[c];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sort_rows_by_neighborhood_contrast(int rows, int cols, float matrix[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    float score[rows];

    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        if (cols == 1) {
            float v = matrix[r][0];
            acc = (v < 0.0f) ? -v : v;
        } else {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            int c = 1;
            int limit = cols - 1;
            while (c < limit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - c));
                vfloat32m1_t vleft = __riscv_vle32_v_f32m1(&matrix[r][c - 1], vl);
                vfloat32m1_t vmid = __riscv_vle32_v_f32m1(&matrix[r][c], vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(&matrix[r][c + 1], vl);
                vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(vleft, vright, vl);
                vfloat32m1_t vscaled_mid = __riscv_vfmul_vf_f32m1(vmid, -2.0f, vl);
                vfloat32m1_t vlap = __riscv_vfadd_vv_f32m1(vsum, vscaled_mid, vl);
                vfloat32m1_t vabs = __riscv_vfsgnjx_vv_f32m1(vlap, vlap, vl);
                vacc = __riscv_vfadd_vv_f32m1(vacc, vabs, vl);
                c += (int)vl;
            }

            vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
            vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            float partial[1];
            __riscv_vse32_v_f32m1(partial, vred, 1);
            acc = partial[0];
        }
        score[r] = acc;
    }

    for (int gap = rows / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < rows; ++i) {
            float tmp_score = score[i];
            float tmp_row[cols];

            int c0 = 0;
            while (c0 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(&matrix[i][c0], vl);
                __riscv_vse32_v_f32m1(&tmp_row[c0], v, vl);
                c0 += (int)vl;
            }

            int j;
            for (j = i; j >= gap && score[j - gap] < tmp_score; j -= gap) {
                score[j] = score[j - gap];

                int c1 = 0;
                while (c1 < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c1));
                    vfloat32m1_t v = __riscv_vle32_v_f32m1(&matrix[j - gap][c1], vl);
                    __riscv_vse32_v_f32m1(&matrix[j][c1], v, vl);
                    c1 += (int)vl;
                }
            }

            score[j] = tmp_score;

            int c2 = 0;
            while (c2 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c2));
                vfloat32m1_t v = __riscv_vle32_v_f32m1(&tmp_row[c2], vl);
                __riscv_vse32_v_f32m1(&matrix[j][c2], v, vl);
                c2 += (int)vl;
            }
        }
    }
}
