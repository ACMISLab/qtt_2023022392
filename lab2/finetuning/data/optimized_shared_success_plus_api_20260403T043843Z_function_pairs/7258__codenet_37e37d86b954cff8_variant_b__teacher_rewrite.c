/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7258
 * Dataset record id: teacher::codenet_37e37d86b954cff8_variant_b::grounded_direct_v1
 * sample_id: codenet_37e37d86b954cff8_variant_b
 * split: test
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
int max_submatrix_sum(int rows, int cols, const int matrix[rows][cols], int col_accum[cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0][0];

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ++c) {
            col_accum[c] = 0;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            for (int c = 0; c < cols; ++c) {
                col_accum[c] += matrix[bottom][c];
            }

            int running = col_accum[0];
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
int max_submatrix_sum(int rows, int cols, const int matrix[rows][cols], int col_accum[cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int best = matrix[0][0];
    int32_t *acc = (int32_t *)(void *)col_accum;

    for (int top = 0; top < rows; ++top) {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
            vint32m4_t z = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4(acc + c, z, vl);
            c += (int)vl;
        }

        for (int bottom = top; bottom < rows; ++bottom) {
            const int32_t *rowp = (const int32_t *)(const void *)matrix[bottom];

            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(cols - c));
                vint32m4_t vacc = __riscv_vle32_v_i32m4(acc + c, vl);
                vint32m4_t vrow = __riscv_vle32_v_i32m4(rowp + c, vl);
                vacc = __riscv_vadd_vv_i32m4(vacc, vrow, vl);
                __riscv_vse32_v_i32m4(acc + c, vacc, vl);
                c += (int)vl;
            }

            int running = col_accum[0];
            if (running > best) {
                best = running;
            }

            for (int c = 1; c < cols; ++c) {
                int v = col_accum[c];
                if (running < 0) {
                    running = v;
                } else {
                    running += v;
                }
                if (running > best) {
                    best = running;
                }
            }
        }
    }

    return best;
}
