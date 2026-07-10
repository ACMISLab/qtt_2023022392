/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4269
 * Dataset record id: teacher::codenet_a41f188eddd31e60_variant_b::grounded_direct_v1
 * sample_id: codenet_a41f188eddd31e60_variant_b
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
int max_submatrix_sum(const int *mat, int rows, int cols) {
    if (mat == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = mat[0];
    int col_acc[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_acc[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols; ++c) {
                col_acc[c] += mat[bottom * cols + c];
            }

            for (int left = 0; left < cols; ++left) {
                int run = 0;
                for (int right = left; right < cols; ++right) {
                    run += col_acc[right];
                    if (run > best) {
                        best = run;
                    }
                }
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_submatrix_sum(const int *mat, int rows, int cols)
{
    if (mat == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = mat[0];
    int col_acc[cols];

    for (int top = 0; top < rows; ++top) {
        int c = 0;
        while (c < cols) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(col_acc + c), vz, vl);
            c += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = mat + bottom * cols;
            c = 0;
            while (c < cols) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vacc = __riscv_vle32_v_i32m1((const int32_t *)(col_acc + c), vl);
                const vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vrow, vl);
                __riscv_vse32_v_i32m1((int32_t *)(col_acc + c), vacc, vl);
                c += (int)vl;
            }

            int running = col_acc[0];
            int best_row = running;
            for (int k = 1; k < cols; ++k) {
                const int x = col_acc[k];
                const int sum = running + x;
                running = (sum > x) ? sum : x;
                if (running > best_row) {
                    best_row = running;
                }
            }

            if (best_row > best) {
                best = best_row;
            }
        }
    }

    return best;
}
