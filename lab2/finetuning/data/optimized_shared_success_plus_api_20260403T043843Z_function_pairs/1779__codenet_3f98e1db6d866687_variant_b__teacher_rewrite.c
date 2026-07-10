/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1779
 * Dataset record id: teacher::codenet_3f98e1db6d866687_variant_b::grounded_direct_v1
 * sample_id: codenet_3f98e1db6d866687_variant_b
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
int pivoted_row_reduce(int n, int m, double B[n][m], double eps) {
    int rank = 0;
    int row = 0;

    for (int col = 0; col < m && row < n; ++col) {
        int pivot = row;
        double max_abs = B[row][col] >= 0.0 ? B[row][col] : -B[row][col];

        for (int r = row + 1; r < n; ++r) {
            double v = B[r][col] >= 0.0 ? B[r][col] : -B[r][col];
            if (v > max_abs) {
                max_abs = v;
                pivot = r;
            }
        }

        if (max_abs <= eps) {
            continue;
        }

        if (pivot != row) {
            for (int c = col; c < m; ++c) {
                double tmp = B[row][c];
                B[row][c] = B[pivot][c];
                B[pivot][c] = tmp;
            }
        }

        double pivot_val = B[row][col];
        for (int c = col; c < m; ++c) {
            B[row][c] /= pivot_val;
        }

        for (int r = row + 1; r < n; ++r) {
            double factor = B[r][col];
            if (factor == 0.0) {
                continue;
            }
            for (int c = col; c < m; ++c) {
                B[r][c] -= factor * B[row][c];
            }
        }

        ++row;
        ++rank;
    }

    return rank;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pivoted_row_reduce(int n, int m, double B[n][m], double eps)
{
    int rank = 0;
    int row = 0;

    for (int col = 0; col < m && row < n; ++col) {
        double *row_ptr = B[row];
        int pivot = row;
        double x0 = row_ptr[col];
        double max_abs = x0 >= 0.0 ? x0 : -x0;

        for (int r = row + 1; r < n; ++r) {
            double v = B[r][col];
            double a = v >= 0.0 ? v : -v;
            if (a > max_abs) {
                max_abs = a;
                pivot = r;
            }
        }

        if (max_abs <= eps) {
            continue;
        }

        if (pivot != row) {
            double *pivot_ptr = B[pivot];
            int c = col;
            while (c < m) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(m - c));
                vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row_ptr + c, vl);
                vfloat64m1_t vpiv = __riscv_vle64_v_f64m1(pivot_ptr + c, vl);
                __riscv_vse64_v_f64m1(row_ptr + c, vpiv, vl);
                __riscv_vse64_v_f64m1(pivot_ptr + c, vrow, vl);
                c += (int)vl;
            }
        }

        row_ptr = B[row];
        double pivot_val = row_ptr[col];
        {
            int c = col;
            while (c < m) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(m - c));
                vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row_ptr + c, vl);
                vrow = __riscv_vfdiv_vf_f64m1(vrow, pivot_val, vl);
                __riscv_vse64_v_f64m1(row_ptr + c, vrow, vl);
                c += (int)vl;
            }
        }

        for (int r = row + 1; r < n; ++r) {
            double *r_ptr = B[r];
            double factor = r_ptr[col];
            if (factor == 0.0) {
                continue;
            }

            int c = col;
            while (c < m) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(m - c));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(r_ptr + c, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(row_ptr + c, vl);
                vfloat64m1_t vm = __riscv_vfmul_vf_f64m1(vp, factor, vl);
                vr = __riscv_vfsub_vv_f64m1(vr, vm, vl);
                __riscv_vse64_v_f64m1(r_ptr + c, vr, vl);
                c += (int)vl;
            }
        }

        ++row;
        ++rank;
    }

    return rank;
}
