/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5108
 * Dataset record id: teacher::codenet_c87bf929b71bb100_variant_b::grounded_direct_v1
 * sample_id: codenet_c87bf929b71bb100_variant_b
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
                    int col_sum = 0;
                    for (int r = top; r <= bottom; ++r) {
                        col_sum += matrix[r * cols + right];
                    }
                    running += col_sum;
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
    const size_t cols_sz = (size_t)cols;
    int col_acc[cols];

    for (int top = 0; top < rows; ++top) {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1(cols_sz - (size_t)c);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(&col_acc[c], vzero, vl);
            c += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + (size_t)bottom * cols_sz;
            int j = 0;
            while (j < cols) {
                size_t vl = __riscv_vsetvl_e32m1(cols_sz - (size_t)j);
                vint32m1_t vacc = __riscv_vle32_v_i32m1(&col_acc[j], vl);
                vint32m1_t vrow = __riscv_vle32_v_i32m1(&row_ptr[j], vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                __riscv_vse32_v_i32m1(&col_acc[j], vacc, vl);
                j += (int)vl;
            }

            int current = col_acc[0];
            int local_best = col_acc[0];
            for (int k = 1; k < cols; ++k) {
                int extended = current + col_acc[k];
                current = (extended > col_acc[k]) ? extended : col_acc[k];
                local_best = (local_best > current) ? local_best : current;
            }
            if (local_best > best) {
                best = local_best;
            }
        }
    }

    return best;
}
