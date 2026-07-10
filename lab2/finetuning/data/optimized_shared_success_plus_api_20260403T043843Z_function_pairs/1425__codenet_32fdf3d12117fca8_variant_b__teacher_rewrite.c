/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1425
 * Dataset record id: teacher::codenet_32fdf3d12117fca8_variant_b::grounded_direct_v1
 * sample_id: codenet_32fdf3d12117fca8_variant_b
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
int maximumSum2D(int rows, int cols, const int *matrix) {
    if (rows <= 0 || cols <= 0 || matrix == 0) {
        return 0;
    }

    int best = matrix[0];
    int col_acc[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_acc[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;
            for (int c = 0; c < cols; ++c) {
                col_acc[c] += row_ptr[c];
            }

            int cur = col_acc[0];
            if (cur > best) {
                best = cur;
            }

            for (int c = 1; c < cols; ++c) {
                if (cur < 0) {
                    cur = col_acc[c];
                } else {
                    cur += col_acc[c];
                }
                if (cur > best) {
                    best = cur;
                }
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximumSum2D(int rows, int cols, const int *matrix)
{
    if (rows <= 0 || cols <= 0 || matrix == 0) {
        return 0;
    }

    int best = matrix[0];
    const int32_t *matrix32 = (const int32_t *)matrix;
    int col_acc[cols];
    int32_t *col_acc32 = (int32_t *)col_acc;
    const size_t colss = (size_t)cols;

    for (int top = 0; top < rows; ++top) {
        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(col_acc32 + c0, z, vl);
            c0 += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int32_t *row_ptr = matrix32 + (size_t)bottom * colss;

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t accv = __riscv_vle32_v_i32m1(col_acc32 + c, vl);
                vint32m1_t rowv = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                accv = __riscv_vadd_vv_i32m1(accv, rowv, vl);
                __riscv_vse32_v_i32m1(col_acc32 + c, accv, vl);
                c += (int)vl;
            }

            int cur = col_acc[0];
            if (cur > best) {
                best = cur;
            }

            for (int cc = 1; cc < cols; ++cc) {
                int v = col_acc[cc];
                if (cur < 0) {
                    cur = v;
                } else {
                    cur += v;
                }
                if (cur > best) {
                    best = cur;
                }
            }
        }
    }

    return best;
}
