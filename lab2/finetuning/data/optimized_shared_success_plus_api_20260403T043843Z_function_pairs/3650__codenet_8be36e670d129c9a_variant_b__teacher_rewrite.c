/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3650
 * Dataset record id: teacher::codenet_8be36e670d129c9a_variant_b::grounded_direct_v1
 * sample_id: codenet_8be36e670d129c9a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int count_dense_neighborhoods(const int *matrix, int rows, int cols, int radius, int min_nonzero) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0 || min_nonzero <= 0) {
        return 0;
    }

    int dense_cells = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int nonzero = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    if (row_ptr[cc] != 0) {
                        ++nonzero;
                    }
                }
            }

            if (nonzero >= min_nonzero) {
                ++dense_cells;
            }
        }
    }

    return dense_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_dense_neighborhoods(const int *matrix, int rows, int cols, int radius, int min_nonzero)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0 || min_nonzero <= 0) {
        return 0;
    }

    int dense_cells = 0;

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        int r1 = r + radius;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c0 = c - radius;
            int c1 = c + radius;
            if (c0 < 0) c0 = 0;
            if (c1 >= cols) c1 = cols - 1;

            int nonzero = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = matrix + rr * cols;
                int span = c1 - c0 + 1;
                const int *p = row_ptr + c0;

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)span);
                vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

                while (span > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)span);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)p, vl);
                    vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                    vcnt = __riscv_vadd_vx_i32m1_tumu(m, vcnt, vcnt, 1, vl);
                    p += vl;
                    span -= (int)vl;
                }

                vint32m1_t red =
                    __riscv_vredsum_vs_i32m1_i32m1(vcnt, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
                nonzero += __riscv_vmv_x_s_i32m1_i32(red);

                if (nonzero >= min_nonzero) {
                    break;
                }
            }

            if (nonzero >= min_nonzero) {
                ++dense_cells;
            }
        }
    }

    return dense_cells;
}
