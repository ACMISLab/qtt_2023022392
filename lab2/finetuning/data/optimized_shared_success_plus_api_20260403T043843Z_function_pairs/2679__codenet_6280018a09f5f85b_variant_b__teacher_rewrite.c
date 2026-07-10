/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2679
 * Dataset record id: teacher::codenet_6280018a09f5f85b_variant_b::grounded_direct_v1
 * sample_id: codenet_6280018a09f5f85b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
int max_target_submatrix_area_k_mismatch(const int *matrix, int rows, int cols, int target, int k, int *col_mismatch) {
    if (!matrix || !col_mismatch || rows <= 0 || cols <= 0 || k < 0) {
        return 0;
    }

    int best_area = 0;
    int top = 0;
    while (top < rows) {
        int c = 0;
        while (c < cols) {
            col_mismatch[c] = 0;
            c++;
        }

        int bottom = top;
        while (bottom < rows) {
            c = 0;
            while (c < cols) {
                if (matrix[bottom * cols + c] != target) {
                    col_mismatch[c] += 1;
                }
                c++;
            }

            int left = 0;
            int right = 0;
            int window_mismatch = 0;
            while (right < cols) {
                window_mismatch += col_mismatch[right];
                right++;

                while (window_mismatch > k && left < right) {
                    window_mismatch -= col_mismatch[left];
                    left++;
                }

                int width = right - left;
                int height = bottom - top + 1;
                int area = width * height;
                if (area > best_area) {
                    best_area = area;
                }
            }

            bottom++;
        }

        top++;
    }

    return best_area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_target_submatrix_area_k_mismatch(const int *matrix, int rows, int cols, int target, int k, int *col_mismatch)
{
    if (!matrix || !col_mismatch || rows <= 0 || cols <= 0 || k < 0) {
        return 0;
    }

    int best_area = 0;

    int top = 0;
    while (top < rows) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(col_mismatch + c), vzero, vl);
            c += (int)vl;
        }

        int bottom = top;
        while (bottom < rows) {
            const int32_t *row_ptr = (const int32_t *)(matrix + bottom * cols);

            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t vrow = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                vint32m1_t vmis = __riscv_vle32_v_i32m1((const int32_t *)(col_mismatch + c), vl);
                vbool32_t m_mis = __riscv_vmsne_vx_i32m1_b32(vrow, target, vl);
                vmis = __riscv_vadd_vx_i32m1_m(m_mis, vmis, 1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(col_mismatch + c), vmis, vl);

                c += (int)vl;
            }

            int left = 0;
            int right = 0;
            int window_mismatch = 0;
            while (right < cols) {
                window_mismatch += col_mismatch[right];
                right++;

                while (window_mismatch > k && left < right) {
                    window_mismatch -= col_mismatch[left];
                    left++;
                }

                int width = right - left;
                int height = bottom - top + 1;
                int area = width * height;
                if (area > best_area) {
                    best_area = area;
                }
            }

            bottom++;
        }

        top++;
    }

    return best_area;
}
