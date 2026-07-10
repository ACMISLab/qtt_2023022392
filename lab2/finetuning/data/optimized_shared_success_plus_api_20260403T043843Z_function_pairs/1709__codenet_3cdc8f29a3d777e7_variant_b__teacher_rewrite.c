/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1709
 * Dataset record id: teacher::codenet_3cdc8f29a3d777e7_variant_b::grounded_direct_v1
 * sample_id: codenet_3cdc8f29a3d777e7_variant_b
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
int max_submatrix_sum_bruteforce(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = -2147483647 - 1;

    for (int top = 0; top < rows; ++top) {
        for (int left = 0; left < cols; ++left) {
            for (int bottom = top; bottom < rows; ++bottom) {
                for (int right = left; right < cols; ++right) {
                    int sum = 0;
                    for (int r = top; r <= bottom; ++r) {
                        const int *row_ptr = matrix + r * cols + left;
                        for (int c = left; c <= right; ++c) {
                            sum += row_ptr[c - left];
                        }
                    }
                    if (sum > best) {
                        best = sum;
                    }
                }
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_submatrix_sum_bruteforce(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = -2147483647 - 1;

    const int32_t *m = (const int32_t *)matrix;
    int32_t col_sums[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(col_sums + c, vzero, vl);
            c += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int32_t *row = m + (size_t)bottom * (size_t)cols;

            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vs = __riscv_vle32_v_i32m1(col_sums + c, vl);
                vint32m1_t vr = __riscv_vle32_v_i32m1(row + c, vl);
                vs = __riscv_vadd_vv_i32m1(vs, vr, vl);
                __riscv_vse32_v_i32m1(col_sums + c, vs, vl);
                c += (int)vl;
            }

            int cur = col_sums[0];
            int local_best = col_sums[0];
            for (int c = 1; c < cols; ++c) {
                int v = (int)col_sums[c];
                cur = (cur > 0) ? (cur + v) : v;
                if (cur > local_best) {
                    local_best = cur;
                }
            }
            if (local_best > best) {
                best = local_best;
            }
        }
    }

    return best;
}
