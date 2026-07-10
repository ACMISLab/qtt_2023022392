/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4031
 * Dataset record id: teacher::codenet_9b2d9d1a40a9c35c_variant_b::grounded_direct_v1
 * sample_id: codenet_9b2d9d1a40a9c35c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
void matrix_neighbor_elimination(int rows, int cols, int pivot, double a[rows][cols]) {
    if (rows <= 0 || cols <= 0 || pivot < 0 || pivot >= rows || pivot >= cols) {
        return;
    }

    const int tile = 8;
    for (int r0 = 0; r0 < rows; r0 += tile) {
        int r1 = r0 + tile;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int r = r0; r < r1; ++r) {
            if (r == pivot) {
                continue;
            }

            double factor = a[r][pivot];
            if (factor == 0.0) {
                continue;
            }

            for (int c0 = pivot + 1; c0 < cols; c0 += tile) {
                int c1 = c0 + tile;
                if (c1 > cols) {
                    c1 = cols;
                }

                for (int c = c0; c < c1; ++c) {
                    double stencil = a[pivot][c];
                    if (c - 1 > pivot) {
                        stencil += 0.5 * a[pivot][c - 1];
                    }
                    if (c + 1 < cols) {
                        stencil += 0.5 * a[pivot][c + 1];
                    }
                    a[r][c] -= factor * stencil;
                }
            }

            a[r][pivot] = 0.0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighbor_elimination(int rows, int cols, int pivot, double a[rows][cols])
{
    if (rows <= 0 || cols <= 0 || pivot < 0 || pivot >= rows || pivot >= cols) {
        return;
    }

    double *pivot_row = a[pivot];
    const int start_col = pivot + 1;

    for (int r = 0; r < rows; ++r) {
        if (r == pivot) {
            continue;
        }

        double *row = a[r];
        const double factor = row[pivot];
        if (factor == 0.0) {
            continue;
        }

        if (start_col < cols) {
            int c = start_col;

            {
                double stencil = pivot_row[c];
                if (c + 1 < cols) {
                    stencil += 0.5 * pivot_row[c + 1];
                }
                row[c] -= factor * stencil;
            }

            c = start_col + 1;
            const int interior_end = cols - 1;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(interior_end - c));

                vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row + c, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(pivot_row + c, vl);
                vfloat64m1_t vleft = __riscv_vle64_v_f64m1(pivot_row + c - 1, vl);
                vfloat64m1_t vright = __riscv_vle64_v_f64m1(pivot_row + c + 1, vl);

                vfloat64m1_t vstencil = vp;
                vstencil = __riscv_vfmacc_vf_f64m1(vstencil, 0.5, vleft, vl);
                vstencil = __riscv_vfmacc_vf_f64m1(vstencil, 0.5, vright, vl);

                vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vstencil, factor, vl);
                vrow = __riscv_vfsub_vv_f64m1(vrow, vprod, vl);
                __riscv_vse64_v_f64m1(row + c, vrow, vl);

                c += (int)vl;
            }

            if (cols - 1 > start_col) {
                const int last = cols - 1;
                double stencil = pivot_row[last];
                if (last - 1 > pivot) {
                    stencil += 0.5 * pivot_row[last - 1];
                }
                row[last] -= factor * stencil;
            }
        }

        row[pivot] = 0.0;
    }
}
