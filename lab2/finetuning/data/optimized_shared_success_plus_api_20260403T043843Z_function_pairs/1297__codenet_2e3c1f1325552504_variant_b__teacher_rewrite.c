/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1297
 * Dataset record id: teacher::codenet_2e3c1f1325552504_variant_b::grounded_direct_v1
 * sample_id: codenet_2e3c1f1325552504_variant_b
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
void reorder_columns_by_l2(float *matrix, int rows, int cols) {
    if (!matrix || rows <= 0 || cols <= 1) {
        return;
    }

    for (int pass = cols - 1; pass > 0; --pass) {
        for (int c = 0; c < pass; ++c) {
            float left_norm = 0.0f;
            float right_norm = 0.0f;

            for (int r = 0; r < rows; ++r) {
                float lv = matrix[r * cols + c];
                float rv = matrix[r * cols + (c + 1)];
                left_norm += lv * lv;
                right_norm += rv * rv;
            }

            if (left_norm < right_norm) {
                for (int r = 0; r < rows; ++r) {
                    float tmp = matrix[r * cols + c];
                    matrix[r * cols + c] = matrix[r * cols + (c + 1)];
                    matrix[r * cols + (c + 1)] = tmp;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reorder_columns_by_l2(float *matrix, int rows, int cols)
{
    if (!matrix || rows <= 0 || cols <= 1) {
        return;
    }

    float norms[cols];
    for (int c = 0; c < cols; ++c) {
        norms[c] = 0.0f;
    }

    for (int r = 0; r < rows; ++r) {
        float *row_ptr = matrix + (size_t)r * (size_t)cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t row_vec = __riscv_vle32_v_f32m1(row_ptr + c, vl);
            vfloat32m1_t sq_vec = __riscv_vfmul_vv_f32m1(row_vec, row_vec, vl);
            vfloat32m1_t norm_vec = __riscv_vle32_v_f32m1(norms + c, vl);
            norm_vec = __riscv_vfadd_vv_f32m1(norm_vec, sq_vec, vl);
            __riscv_vse32_v_f32m1(norms + c, norm_vec, vl);

            c += (int)vl;
        }
    }

    ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(float);
    for (int pass = cols - 1; pass > 0; --pass) {
        for (int c = 0; c < pass; ++c) {
            if (norms[c] < norms[c + 1]) {
                float tn = norms[c];
                norms[c] = norms[c + 1];
                norms[c + 1] = tn;

                int r = 0;
                while (r < rows) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
                    float *base = matrix + (size_t)r * (size_t)cols + c;
                    vfloat32m1_t col0 = __riscv_vlse32_v_f32m1(base, row_stride_bytes, vl);
                    vfloat32m1_t col1 = __riscv_vlse32_v_f32m1(base + 1, row_stride_bytes, vl);
                    __riscv_vsse32_v_f32m1(base, row_stride_bytes, col1, vl);
                    __riscv_vsse32_v_f32m1(base + 1, row_stride_bytes, col0, vl);
                    r += (int)vl;
                }
            }
        }
    }
}
