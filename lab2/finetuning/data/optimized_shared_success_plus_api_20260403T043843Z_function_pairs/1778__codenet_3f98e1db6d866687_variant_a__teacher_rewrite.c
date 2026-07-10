/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1778
 * Dataset record id: teacher::codenet_3f98e1db6d866687_variant_a::grounded_direct_v1
 * sample_id: codenet_3f98e1db6d866687_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_fp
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
int eliminate_with_column_pivot(double *mat, double *vec, int n, int col, double eps) {
    if (!mat || !vec || n <= 0 || col < 0 || col >= n) {
        return -1;
    }

    int pivot_row = col;
    double max_abs = mat[col * n + col];
    max_abs = (max_abs < 0.0) ? -max_abs : max_abs;

    for (int r = col + 1; r < n; ++r) {
        double v = mat[r * n + col];
        double av = (v < 0.0) ? -v : v;
        if (av > max_abs) {
            max_abs = av;
            pivot_row = r;
        }
    }

    if (max_abs <= eps) {
        return 0;
    }

    if (pivot_row != col) {
        for (int c = 0; c < n; ++c) {
            double tmp = mat[col * n + c];
            mat[col * n + c] = mat[pivot_row * n + c];
            mat[pivot_row * n + c] = tmp;
        }
        double tb = vec[col];
        vec[col] = vec[pivot_row];
        vec[pivot_row] = tb;
    }

    double pivot = mat[col * n + col];
    for (int r = col + 1; r < n; ++r) {
        double factor = mat[r * n + col] / pivot;
        if (factor == 0.0) {
            continue;
        }
        mat[r * n + col] = 0.0;
        for (int c = col + 1; c < n; ++c) {
            mat[r * n + c] -= factor * mat[col * n + c];
        }
        vec[r] -= factor * vec[col];
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int eliminate_with_column_pivot(double *mat, double *vec, int n, int col, double eps)
{
    if (!mat || !vec || n <= 0 || col < 0 || col >= n) {
        return -1;
    }

    int pivot_row = col;
    double max_abs = mat[col * n + col];
    max_abs = (max_abs < 0.0) ? -max_abs : max_abs;

    for (int r = col + 1; r < n; ++r) {
        double v = mat[r * n + col];
        double av = (v < 0.0) ? -v : v;
        if (av > max_abs) {
            max_abs = av;
            pivot_row = r;
        }
    }

    if (max_abs <= eps) {
        return 0;
    }

    if (pivot_row != col) {
        double *row_col = mat + col * n;
        double *row_piv = mat + pivot_row * n;
        for (int c = 0; c < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(row_col + c, vl);
            vfloat64m1_t vb = __riscv_vle64_v_f64m1(row_piv + c, vl);
            __riscv_vse64_v_f64m1(row_col + c, vb, vl);
            __riscv_vse64_v_f64m1(row_piv + c, va, vl);
            c += (int)vl;
        }
        double tb = vec[col];
        vec[col] = vec[pivot_row];
        vec[pivot_row] = tb;
    }

    double pivot = mat[col * n + col];
    double *pivot_row_ptr = mat + col * n;
    double vec_col = vec[col];

    for (int r = col + 1; r < n; ++r) {
        double *row_ptr = mat + r * n;
        double factor = row_ptr[col] / pivot;
        if (factor == 0.0) {
            continue;
        }

        row_ptr[col] = 0.0;

        for (int c = col + 1; c < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
            vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row_ptr + c, vl);
            vfloat64m1_t vpiv = __riscv_vle64_v_f64m1(pivot_row_ptr + c, vl);
            vfloat64m1_t vscaled = __riscv_vfmul_vf_f64m1(vpiv, factor, vl);
            vfloat64m1_t vout = __riscv_vfsub_vv_f64m1(vrow, vscaled, vl);
            __riscv_vse64_v_f64m1(row_ptr + c, vout, vl);
            c += (int)vl;
        }

        vec[r] -= factor * vec_col;
    }

    return 1;
}
