/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1702
 * Dataset record id: teacher::codenet_3c730265afc1850a_variant_b::grounded_direct_v1
 * sample_id: codenet_3c730265afc1850a_variant_b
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
int max_submatrix_sum(const int *matrix, int rows, int cols, int *col_accum) {
    if (!matrix || !col_accum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_accum[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;

            for (int c = 0; c < cols; ++c) {
                col_accum[c] += row_ptr[c];
            }

            int end_here = col_accum[0];
            if (end_here > best) {
                best = end_here;
            }

            for (int c = 1; c < cols; ++c) {
                end_here = (end_here < 0) ? col_accum[c] : (end_here + col_accum[c]);
                if (end_here > best) {
                    best = end_here;
                }
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_submatrix_sum(const int *matrix, int rows, int cols, int *col_accum)
{
    if (!matrix || !col_accum || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0];

    for (int top = 0; top < rows; ++top) {
        for (int c0 = 0; c0 < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(col_accum + c0), vz, vl);
            c0 += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;

            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(col_accum + c), vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                __riscv_vse32_v_i32m1((int32_t *)(col_accum + c), vsum, vl);
                c += (int)vl;
            }

            int end_here = col_accum[0];
            if (end_here > best) {
                best = end_here;
            }

            for (int c = 1; c < cols; ++c) {
                int x = col_accum[c];
                end_here = (end_here < 0) ? x : (end_here + x);
                if (end_here > best) {
                    best = end_here;
                }
            }
        }
    }

    return best;
}
