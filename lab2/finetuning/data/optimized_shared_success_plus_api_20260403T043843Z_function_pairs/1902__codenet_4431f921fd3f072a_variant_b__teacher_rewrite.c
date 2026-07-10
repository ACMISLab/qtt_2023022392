/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1902
 * Dataset record id: teacher::codenet_4431f921fd3f072a_variant_b::grounded_direct_v1
 * sample_id: codenet_4431f921fd3f072a_variant_b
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
int max_submatrix_sum(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0];

    for (int top = 0; top < rows; ++top) {
        for (int bottom = top; bottom < rows; ++bottom) {
            for (int left = 0; left < cols; ++left) {
                int running = 0;
                for (int right = left; right < cols; ++right) {
                    for (int r = top; r <= bottom; ++r) {
                        running += matrix[r * cols + right];
                    }
                    if (running > best) {
                        best = running;
                    }
                }
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_submatrix_sum(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0];
    int colsum[cols];

    for (int top = 0; top < rows; ++top) {
        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(colsum + c0), vz, vl);
            c0 += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vcol = __riscv_vle32_v_i32m1((const int32_t *)(colsum + c), vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcol, vrow, vl);
                __riscv_vse32_v_i32m1((int32_t *)(colsum + c), vsum, vl);
                c += (int)vl;
            }

            int running = colsum[0];
            int local_best = colsum[0];
            for (int i = 1; i < cols; ++i) {
                if (running > 0) {
                    running += colsum[i];
                } else {
                    running = colsum[i];
                }
                if (running > local_best) {
                    local_best = running;
                }
            }

            if (local_best > best) {
                best = local_best;
            }
        }
    }

    return best;
}
