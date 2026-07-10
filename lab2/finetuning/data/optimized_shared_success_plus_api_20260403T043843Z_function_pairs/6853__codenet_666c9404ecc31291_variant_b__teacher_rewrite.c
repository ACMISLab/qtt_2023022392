/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6853
 * Dataset record id: teacher::codenet_666c9404ecc31291_variant_b::grounded_direct_v1
 * sample_id: codenet_666c9404ecc31291_variant_b
 * split: val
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
long max_submatrix_sum(const int *matrix, int rows, int cols) {
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long best = matrix[0];
    long column_sum[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            column_sum[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row = matrix + (long)bottom * cols;
            for (int c = 0; c < cols; ++c) {
                column_sum[c] += row[c];
            }

            long running = column_sum[0];
            long line_best = column_sum[0];
            for (int c = 1; c < cols; ++c) {
                long with_prev = running + column_sum[c];
                running = (column_sum[c] > with_prev) ? column_sum[c] : with_prev;
                line_best = (line_best > running) ? line_best : running;
            }

            if (line_best > best) {
                best = line_best;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long max_submatrix_sum(const int *matrix, int rows, int cols)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    long best = matrix[0];
    long column_sum[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - c));
            vint64m2_t vz = __riscv_vmv_v_x_i64m2(0, vl);
            __riscv_vse64_v_i64m2((int64_t *)(void *)(column_sum + c), vz, vl);
            c += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int32_t *row = (const int32_t *)(matrix + (long)bottom * cols);

            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - c));
                vint64m2_t vcol = __riscv_vle64_v_i64m2((const int64_t *)(const void *)(column_sum + c), vl);
                vint32m1_t vrow32 = __riscv_vle32_v_i32m1(row + c, vl);
                vint64m2_t vrow64 = __riscv_vwadd_vx_i64m2(vrow32, 0, vl);
                vcol = __riscv_vadd_vv_i64m2(vcol, vrow64, vl);
                __riscv_vse64_v_i64m2((int64_t *)(void *)(column_sum + c), vcol, vl);
                c += (int)vl;
            }

            long running = column_sum[0];
            long line_best = column_sum[0];
            for (int c = 1; c < cols; ++c) {
                long cur = column_sum[c];
                long with_prev = running + cur;
                running = (cur > with_prev) ? cur : with_prev;
                line_best = (line_best > running) ? line_best : running;
            }

            if (line_best > best) {
                best = line_best;
            }
        }
    }

    return best;
}
