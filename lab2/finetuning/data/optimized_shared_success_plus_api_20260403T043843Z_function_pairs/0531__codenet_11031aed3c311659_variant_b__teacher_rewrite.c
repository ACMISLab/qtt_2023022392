/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0531
 * Dataset record id: teacher::codenet_11031aed3c311659_variant_b::grounded_direct_v1
 * sample_id: codenet_11031aed3c311659_variant_b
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
long long max_submatrix_sum(int rows, int cols, const int matrix[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best = (long long)matrix[0][0];
    long long col_acc[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_acc[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols; ++c) {
                col_acc[c] += (long long)matrix[bottom][c];
            }

            long long current = col_acc[0];
            long long local_best = col_acc[0];
            for (int c = 1; c < cols; ++c) {
                if (current < 0) {
                    current = col_acc[c];
                } else {
                    current += col_acc[c];
                }
                if (current > local_best) {
                    local_best = current;
                }
            }

            if (local_best > best) {
                best = local_best;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_submatrix_sum(int rows, int cols, const int matrix[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best = (long long)matrix[0][0];
    long col_acc[cols];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - c));
            vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl);
            __riscv_vse64_v_i64m2(&col_acc[c], vzero, vl);
            c += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols;) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - c));
                vint64m2_t vacc = __riscv_vle64_v_i64m2(&col_acc[c], vl);
                vint32m1_t vrow32 = __riscv_vle32_v_i32m1(&matrix[bottom][c], vl);
                vint64m2_t vrow64 = __riscv_vsext_vf2_i64m2(vrow32, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vrow64, vl);
                __riscv_vse64_v_i64m2(&col_acc[c], vacc, vl);
                c += (int)vl;
            }

            long long current = (long long)col_acc[0];
            long long local_best = (long long)col_acc[0];
            for (int c = 1; c < cols; ++c) {
                long long v = (long long)col_acc[c];
                if (current < 0) {
                    current = v;
                } else {
                    current += v;
                }
                if (current > local_best) {
                    local_best = current;
                }
            }

            if (local_best > best) {
                best = local_best;
            }
        }
    }

    return best;
}
