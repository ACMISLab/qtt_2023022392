/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1174
 * Dataset record id: teacher::codenet_29e5903fb271842a_variant_b::grounded_direct_v1
 * sample_id: codenet_29e5903fb271842a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void count_equal_previous_rows(const int *mat, int rows, int cols, int stride, int *appear) {
    if (rows <= 0) {
        return;
    }

    if (cols <= 0 || stride < cols) {
        for (int i = 0; i < rows; ++i) {
            appear[i] = 0;
        }
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int matches = 0;
        int row_i = i * stride;

        for (int l = 0; l < i; ++l) {
            int row_l = l * stride;
            int same = 1;

            if (mat[row_i] != mat[row_l] || mat[row_i + cols - 1] != mat[row_l + cols - 1]) {
                same = 0;
            } else {
                int c = 0;
                for (; c + 3 < cols; c += 4) {
                    if (mat[row_i + c] != mat[row_l + c] ||
                        mat[row_i + c + 1] != mat[row_l + c + 1] ||
                        mat[row_i + c + 2] != mat[row_l + c + 2] ||
                        mat[row_i + c + 3] != mat[row_l + c + 3]) {
                        same = 0;
                        break;
                    }
                }
                for (; same && c < cols; ++c) {
                    if (mat[row_i + c] != mat[row_l + c]) {
                        same = 0;
                    }
                }
            }

            if (same) {
                ++matches;
            }
        }

        appear[i] = matches;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_equal_previous_rows(const int *mat, int rows, int cols, int stride, int *appear)
{
    if (rows <= 0) {
        return;
    }

    if (cols <= 0 || stride < cols) {
        for (int i = 0; i < rows; ++i) {
            appear[i] = 0;
        }
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int matches = 0;
        const int *row_i_ptr = mat + i * stride;

        for (int l = 0; l < i; ++l) {
            int same = 1;
            const int *row_l_ptr = mat + l * stride;

            if (row_i_ptr[0] != row_l_ptr[0] || row_i_ptr[cols - 1] != row_l_ptr[cols - 1]) {
                same = 0;
            } else {
                int c = 0;
                while (c < cols) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                    vint32m1_t vi = __riscv_vle32_v_i32m1(row_i_ptr + c, vl);
                    vint32m1_t vlv = __riscv_vle32_v_i32m1(row_l_ptr + c, vl);

                    vbool32_t m_ne = __riscv_vmsne_vv_i32m1_b32(vi, vlv, vl);
                    if (__riscv_vfirst_m_b32(m_ne, vl) >= 0) {
                        same = 0;
                        break;
                    }

                    c += (int)vl;
                }
            }

            if (same) {
                ++matches;
            }
        }

        appear[i] = matches;
    }
}
