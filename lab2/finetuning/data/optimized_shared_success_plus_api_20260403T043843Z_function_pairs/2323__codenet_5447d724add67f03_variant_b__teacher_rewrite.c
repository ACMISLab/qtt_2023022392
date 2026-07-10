/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2323
 * Dataset record id: teacher::codenet_5447d724add67f03_variant_b::grounded_direct_v1
 * sample_id: codenet_5447d724add67f03_variant_b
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
int compute_row_tail_stencil(const int *time_mat,
                             const float *value_mat,
                             int rows,
                             int cols,
                             const int *cutoff_by_row,
                             float *row_score)
{
    int i, processed;
    if (time_mat == 0 || value_mat == 0 || cutoff_by_row == 0 || row_score == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    i = 0;
    while (i < rows) {
        row_score[i] = 0.0f;
        i++;
    }

    processed = 0;
    i = 0;
    while (i < rows - 1) {
        int base = i * cols;
        int j = 0;
        int k;
        float acc = 0.0f;

        while (j < cols && time_mat[base + j] > cutoff_by_row[i]) {
            j++;
        }

        k = j + 1;
        while (k < cols) {
            int idx = base + k;
            int up_idx = (i > 0) ? ((i - 1) * cols + k) : idx;
            int down_idx = ((i + 1) < rows) ? ((i + 1) * cols + k) : idx;
            int left_idx = (k > 0) ? (idx - 1) : idx;
            int right_idx = ((k + 1) < cols) ? (idx + 1) : idx;

            acc += value_mat[idx] * 0.60f
                 + (value_mat[up_idx] + value_mat[down_idx]) * 0.15f
                 + (value_mat[left_idx] + value_mat[right_idx]) * 0.05f;
            k++;
        }

        row_score[i] = acc;
        processed++;
        i++;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_row_tail_stencil(const int *time_mat, const float *value_mat, int rows, int cols, const int *cutoff_by_row, float *row_score)
{
    if (time_mat == 0 || value_mat == 0 || cutoff_by_row == 0 || row_score == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        row_score[i] = 0.0f;
    }

    int processed = 0;
    for (int i = 0; i < rows - 1; ++i) {
        int base = i * cols;
        const float *row_ptr = value_mat + base;
        const float *up_row_ptr = (i > 0) ? (value_mat + (i - 1) * cols) : row_ptr;
        const float *down_row_ptr = value_mat + (i + 1) * cols;
        const int cutoff = cutoff_by_row[i];

        int j = 0;
        while (j < cols && time_mat[base + j] > cutoff_by_row[i]) {
            j++;
        }

        int k0 = j + 1;
        float acc = 0.0f;

        int vec_end = cols - 1;
        if (k0 < vec_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - k0));
            vfloat32m1_t v_zero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t v_acc = v_zero;

            int k = k0;
            for (; k + (int)vl <= vec_end; k += (int)vl) {
                vfloat32m1_t v_center = __riscv_vle32_v_f32m1(row_ptr + k, vl);
                vfloat32m1_t v_up = __riscv_vle32_v_f32m1(up_row_ptr + k, vl);
                vfloat32m1_t v_down = __riscv_vle32_v_f32m1(down_row_ptr + k, vl);
                vfloat32m1_t v_left = __riscv_vle32_v_f32m1(row_ptr + k - 1, vl);
                vfloat32m1_t v_right = __riscv_vle32_v_f32m1(row_ptr + k + 1, vl);

                vfloat32m1_t v_sum = __riscv_vfmul_vf_f32m1(v_center, 0.60f, vl);
                vfloat32m1_t v_ud = __riscv_vfadd_vv_f32m1(v_up, v_down, vl);
                vfloat32m1_t v_lr = __riscv_vfadd_vv_f32m1(v_left, v_right, vl);
                v_sum = __riscv_vfmacc_vf_f32m1(v_sum, 0.15f, v_ud, vl);
                v_sum = __riscv_vfmacc_vf_f32m1(v_sum, 0.05f, v_lr, vl);

                v_acc = __riscv_vfadd_vv_f32m1(v_acc, v_sum, vl);
            }

            vfloat32m1_t v_red = __riscv_vfredusum_vs_f32m1_f32m1(v_acc, v_zero, vl);
            acc += __riscv_vfmv_f_s_f32m1_f32(v_red);

            for (; k < vec_end; ++k) {
                float center = row_ptr[k];
                float up = up_row_ptr[k];
                float down = down_row_ptr[k];
                float left = row_ptr[k - 1];
                float right = row_ptr[k + 1];
                acc += center * 0.60f + (up + down) * 0.15f + (left + right) * 0.05f;
            }
        }

        if (k0 < cols) {
            int k_last = cols - 1;
            if (k_last >= k0) {
                float center = row_ptr[k_last];
                float up = up_row_ptr[k_last];
                float down = down_row_ptr[k_last];
                float left = (k_last > 0) ? row_ptr[k_last - 1] : center;
                float right = center;
                acc += center * 0.60f + (up + down) * 0.15f + (left + right) * 0.05f;
            }
        }

        row_score[i] = acc;
        processed++;
    }

    return processed;
}
