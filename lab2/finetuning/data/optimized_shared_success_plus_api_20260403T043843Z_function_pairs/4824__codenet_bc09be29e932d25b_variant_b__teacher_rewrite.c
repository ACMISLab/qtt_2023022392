/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4824
 * Dataset record id: teacher::codenet_bc09be29e932d25b_variant_b::grounded_direct_v1
 * sample_id: codenet_bc09be29e932d25b_variant_b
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
int count_target_subblocks_nonnegative(const int *matrix, int rows, int cols, int block_rows, int target) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_rows > rows) {
        return 0;
    }

    int count = 0;
    for (int top = 0; top + block_rows <= rows; ++top) {
        for (int left = 0; left < cols; ++left) {
            int running = 0;
            for (int right = left; right < cols; ++right) {
                int column_sum = 0;
                for (int r = top; r < top + block_rows; ++r) {
                    column_sum += matrix[r * cols + right];
                }
                running += column_sum;
                if (running == target) {
                    ++count;
                } else if (running > target) {
                    break;
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_subblocks_nonnegative(const int *matrix, int rows, int cols, int block_rows, int target)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_rows > rows) {
        return 0;
    }

    int count = 0;

    for (int top = 0; top + block_rows <= rows; ++top) {
        int colsum[cols];

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
            vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4((int32_t *)(colsum + c), vz, vl);
            c += (int)vl;
        }

        for (int r = top; r < top + block_rows; ++r) {
            const int *row_ptr = matrix + r * cols;
            c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vint32m4_t vacc = __riscv_vle32_v_i32m4((const int32_t *)(colsum + c), vl);
                vint32m4_t vrow = __riscv_vle32_v_i32m4((const int32_t *)(row_ptr + c), vl);
                vint32m4_t vsum = __riscv_vadd_vv_i32m4(vacc, vrow, vl);
                __riscv_vse32_v_i32m4((int32_t *)(colsum + c), vsum, vl);
                c += (int)vl;
            }
        }

        for (int left = 0; left < cols; ++left) {
            int running = 0;
            for (int right = left; right < cols; ++right) {
                running += colsum[right];
                if (running == target) {
                    ++count;
                } else if (running > target) {
                    break;
                }
            }
        }
    }

    return count;
}
