/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7076
 * Dataset record id: teacher::codenet_c339e1ee8530df9a_variant_b::grounded_direct_v1
 * sample_id: codenet_c339e1ee8530df9a_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int search_matrix_ternary_window(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int top = 0;
    int bottom = rows - 1;
    const int row_window = 2;

    while (top <= bottom) {
        if (bottom - top <= row_window) {
            for (int r = top; r <= bottom; ++r) {
                int base = r * cols;
                if (target < matrix[base] || target > matrix[base + cols - 1]) {
                    continue;
                }

                int c = 0;
                for (; c + 3 < cols; c += 4) {
                    if (matrix[base + c] == target) return base + c;
                    if (matrix[base + c + 1] == target) return base + c + 1;
                    if (matrix[base + c + 2] == target) return base + c + 2;
                    if (matrix[base + c + 3] == target) return base + c + 3;
                }
                for (; c < cols; ++c) {
                    if (matrix[base + c] == target) {
                        return base + c;
                    }
                }
            }
            return -1;
        }

        int third = (bottom - top) / 3;
        int mid1 = top + third;
        int mid2 = bottom - third;

        int mid1_first = matrix[mid1 * cols];
        int mid1_last = matrix[mid1 * cols + cols - 1];
        int mid2_first = matrix[mid2 * cols];
        int mid2_last = matrix[mid2 * cols + cols - 1];

        if (target < mid1_first) {
            bottom = mid1 - 1;
        } else if (target > mid2_last) {
            top = mid2 + 1;
        } else if (target >= mid1_first && target <= mid1_last) {
            top = mid1;
            bottom = mid1;
        } else if (target >= mid2_first && target <= mid2_last) {
            top = mid2;
            bottom = mid2;
        } else {
            top = mid1 + 1;
            bottom = mid2 - 1;
        }
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search_matrix_ternary_window(const int *matrix, int rows, int cols, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int top = 0;
    int bottom = rows - 1;
    const int row_window = 2;

    while (top <= bottom) {
        if (bottom - top <= row_window) {
            for (int r = top; r <= bottom; ++r) {
                int base = r * cols;
                if (target < matrix[base] || target > matrix[base + cols - 1]) {
                    continue;
                }

                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base + c), vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
                    long pos = __riscv_vfirst_m_b32(m, vl);
                    if (pos >= 0) {
                        return base + c + (int)pos;
                    }
                    c += (int)vl;
                }
            }
            return -1;
        }

        int third = (bottom - top) / 3;
        int mid1 = top + third;
        int mid2 = bottom - third;

        int mid1_first = matrix[mid1 * cols];
        int mid1_last = matrix[mid1 * cols + cols - 1];
        int mid2_first = matrix[mid2 * cols];
        int mid2_last = matrix[mid2 * cols + cols - 1];

        if (target < mid1_first) {
            bottom = mid1 - 1;
        } else if (target > mid2_last) {
            top = mid2 + 1;
        } else if (target >= mid1_first && target <= mid1_last) {
            top = mid1;
            bottom = mid1;
        } else if (target >= mid2_first && target <= mid2_last) {
            top = mid2;
            bottom = mid2;
        } else {
            top = mid1 + 1;
            bottom = mid2 - 1;
        }
    }

    return -1;
}
