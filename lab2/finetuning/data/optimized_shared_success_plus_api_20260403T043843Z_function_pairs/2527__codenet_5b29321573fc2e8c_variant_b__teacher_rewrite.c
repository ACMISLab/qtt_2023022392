/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2527
 * Dataset record id: teacher::codenet_5b29321573fc2e8c_variant_b::grounded_direct_v1
 * sample_id: codenet_5b29321573fc2e8c_variant_b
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
int eliminate_with_partial_pivot(int n, double a[n][n], double rhs[n], double eps)
{
    if (n <= 0) {
        return -1;
    }

    for (int col = 0; col < n; ++col) {
        int pivot_row = col;
        double max_abs = a[col][col] < 0.0 ? -a[col][col] : a[col][col];

        for (int r = col + 1; r < n; ++r) {
            double cur_abs = a[r][col] < 0.0 ? -a[r][col] : a[r][col];
            if (cur_abs > max_abs) {
                max_abs = cur_abs;
                pivot_row = r;
            }
        }

        if (max_abs <= eps) {
            return col + 1;
        }

        if (pivot_row != col) {
            for (int c = col; c < n; ++c) {
                double tmp = a[col][c];
                a[col][c] = a[pivot_row][c];
                a[pivot_row][c] = tmp;
            }
            double tmp_rhs = rhs[col];
            rhs[col] = rhs[pivot_row];
            rhs[pivot_row] = tmp_rhs;
        }

        double diag = a[col][col];
        for (int r = col + 1; r < n; ++r) {
            double factor = a[r][col] / diag;
            a[r][col] = 0.0;
            for (int c = col + 1; c < n; ++c) {
                a[r][c] -= factor * a[col][c];
            }
            rhs[r] -= factor * rhs[col];
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eliminate_with_partial_pivot(int n, double a[n][n], double rhs[n], double eps)
{
    if (n <= 0) {
        return -1;
    }

    for (int col = 0; col < n; ++col) {
        int pivot_row = col;
        double v0 = a[col][col];
        double max_abs = v0 < 0.0 ? -v0 : v0;

        for (int r = col + 1; r < n; ++r) {
            double vr = a[r][col];
            double cur_abs = vr < 0.0 ? -vr : vr;
            if (cur_abs > max_abs) {
                max_abs = cur_abs;
                pivot_row = r;
            }
        }

        if (max_abs <= eps) {
            return col + 1;
        }

        if (pivot_row != col) {
            double *row_col = a[col];
            double *row_piv = a[pivot_row];
            int c = col;
            while (c < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
                vfloat64m1_t vtop = __riscv_vle64_v_f64m1(row_col + c, vl);
                vfloat64m1_t vpiv = __riscv_vle64_v_f64m1(row_piv + c, vl);
                __riscv_vse64_v_f64m1(row_col + c, vpiv, vl);
                __riscv_vse64_v_f64m1(row_piv + c, vtop, vl);
                c += (int)vl;
            }
            double tmp_rhs = rhs[col];
            rhs[col] = rhs[pivot_row];
            rhs[pivot_row] = tmp_rhs;
        }

        double *pivot_row_ptr = a[col];
        double diag = pivot_row_ptr[col];
        const double rhs_col = rhs[col];
        for (int r = col + 1; r < n; ++r) {
            double *row_r = a[r];
            double factor = row_r[col] / diag;
            row_r[col] = 0.0;

            int c = col + 1;
            while (c < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
                vfloat64m1_t vrv = __riscv_vle64_v_f64m1(row_r + c, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(pivot_row_ptr + c, vl);
                vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vp, factor, vl);
                vrv = __riscv_vfsub_vv_f64m1(vrv, vprod, vl);
                __riscv_vse64_v_f64m1(row_r + c, vrv, vl);
                c += (int)vl;
            }

            rhs[r] -= factor * rhs_col;
        }
    }

    return 0;
}
