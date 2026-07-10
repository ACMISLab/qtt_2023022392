/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4671
 * Dataset record id: teacher::codenet_b4ed0ef741f42042_variant_b::grounded_direct_v1
 * sample_id: codenet_b4ed0ef741f42042_variant_b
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
int max_submatrix_sum_scalar(int rows, int cols, const int matrix[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0][0];
    int col_sum[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_sum[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols; ++c) {
                col_sum[c] += matrix[bottom][c];
            }

            int current = col_sum[0];
            if (current > best) {
                best = current;
            }

            for (int c = 1; c < cols; ++c) {
                current = (current < 0) ? col_sum[c] : (current + col_sum[c]);
                if (current > best) {
                    best = current;
                }
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_submatrix_sum_scalar(int rows, int cols, const int matrix[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0][0];
    int col_sum[cols];

    for (int top = 0; top < rows; ++top) {
        int c0 = 0;
        while (c0 < cols) {
            unsigned long vl = __riscv_vsetvl_e32m8((unsigned long)(cols - c0));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)&col_sum[c0], vz, vl);
            c0 += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            int c = 0;
            while (c < cols) {
                unsigned long vl = __riscv_vsetvl_e32m8((unsigned long)(cols - c));
                vint32m8_t vcol = __riscv_vle32_v_i32m8((const int32_t *)&col_sum[c], vl);
                vint32m8_t vrow = __riscv_vle32_v_i32m8((const int32_t *)&matrix[bottom][c], vl);
                vint32m8_t vsum = __riscv_vadd_vv_i32m8(vcol, vrow, vl);
                __riscv_vse32_v_i32m8((int32_t *)&col_sum[c], vsum, vl);
                c += (int)vl;
            }

            int current = col_sum[0];
            if (current > best) {
                best = current;
            }

            for (int c1 = 1; c1 < cols; ++c1) {
                current = (current < 0) ? col_sum[c1] : (current + col_sum[c1]);
                if (current > best) {
                    best = current;
                }
            }
        }
    }

    return best;
}
