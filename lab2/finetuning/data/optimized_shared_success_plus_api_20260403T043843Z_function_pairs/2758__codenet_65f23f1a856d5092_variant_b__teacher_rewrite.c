/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2758
 * Dataset record id: teacher::codenet_65f23f1a856d5092_variant_b::grounded_direct_v1
 * sample_id: codenet_65f23f1a856d5092_variant_b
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
long long max_submatrix_sum(const int *matrix, int rows, int cols, long long *col_accum)
{
    if (!matrix || !col_accum || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best = (long long)matrix[0];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_accum[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;

            for (int c = 0; c < cols; ++c) {
                col_accum[c] += (long long)row_ptr[c];
            }

            long long running = col_accum[0];
            if (running > best) {
                best = running;
            }

            for (int c = 1; c < cols; ++c) {
                if (running < 0) {
                    running = col_accum[c];
                } else {
                    running += col_accum[c];
                }

                if (running > best) {
                    best = running;
                }
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_submatrix_sum(const int *matrix, int rows, int cols, long long *col_accum)
{
    if (!matrix || !col_accum || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long best = (long long)matrix[0];

    for (int top = 0; top < rows; ++top) {
        int c0 = 0;
        while (c0 < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c0));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)(void *)(col_accum + c0), vz, vl);
            c0 += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int *row_ptr = matrix + bottom * cols;

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
                int64_t row64[vl];

                for (size_t i = 0; i < vl; ++i) {
                    row64[i] = (int64_t)row_ptr[c + (int)i];
                }

                vint64m1_t vacc = __riscv_vle64_v_i64m1((const int64_t *)(const void *)(col_accum + c), vl);
                vint64m1_t vrow = __riscv_vle64_v_i64m1((const int64_t *)row64, vl);
                vacc = __riscv_vadd_vv_i64m1(vacc, vrow, vl);
                __riscv_vse64_v_i64m1((int64_t *)(void *)(col_accum + c), vacc, vl);

                c += (int)vl;
            }

            long long running = col_accum[0];
            if (running > best) {
                best = running;
            }

            for (int c1 = 1; c1 < cols; ++c1) {
                if (running < 0) {
                    running = col_accum[c1];
                } else {
                    running += col_accum[c1];
                }

                if (running > best) {
                    best = running;
                }
            }
        }
    }

    return best;
}
