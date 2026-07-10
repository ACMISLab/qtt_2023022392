/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4252
 * Dataset record id: teacher::codenet_a351f69cb42697a0_variant_b::grounded_direct_v1
 * sample_id: codenet_a351f69cb42697a0_variant_b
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
int max_submatrix_area_with_k_over_threshold(int rows, int cols, const int matrix[rows][cols], int threshold, int k) {
    if (rows <= 0 || cols <= 0 || k < 0) {
        return 0;
    }

    int best_area = 0;

    for (int top = 0; top < rows; ++top) {
        int col_over[cols];
        for (int c = 0; c < cols; ++c) {
            col_over[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols; ++c) {
                if (matrix[bottom][c] > threshold) {
                    col_over[c] += 1;
                }
            }

            int left = 0;
            int current_over = 0;

            for (int right = 0; right < cols; ++right) {
                current_over += col_over[right];

                while (left <= right && current_over > k) {
                    current_over -= col_over[left];
                    ++left;
                }

                int width = right - left + 1;
                int height = bottom - top + 1;
                int area = width * height;

                if (area > best_area) {
                    best_area = area;
                }
            }
        }
    }

    return best_area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

int max_submatrix_area_with_k_over_threshold(int rows, int cols, const int matrix[rows][cols], int threshold, int k)
{
    if (rows <= 0 || cols <= 0 || k < 0) {
        return 0;
    }

    int best_area = 0;

    for (int top = 0; top < rows; ++top) {
        int col_over[cols];
        for (int c_init = 0; c_init < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c_init));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&col_over[c_init], vz, vl);
            c_init += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&matrix[bottom][c], vl);
                vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)&col_over[c], vl);

                vbool32_t m_inc = __riscv_vmsgt_vx_i32m1_b32(vrow, threshold, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m_inc, vl);
                vcol = __riscv_vadd_vv_i32m1(vcol, vinc, vl);

                __riscv_vse32_v_i32m1((int32_t *)&col_over[c], vcol, vl);
                c += (int)vl;
            }

            int left = 0;
            int current_over = 0;
            int height = bottom - top + 1;

            for (int right = 0; right < cols; ++right) {
                current_over += col_over[right];

                while (left <= right && current_over > k) {
                    current_over -= col_over[left];
                    ++left;
                }

                int width = right - left + 1;
                int area = width * height;
                if (area > best_area) {
                    best_area = area;
                }
            }
        }
    }

    return best_area;
}
