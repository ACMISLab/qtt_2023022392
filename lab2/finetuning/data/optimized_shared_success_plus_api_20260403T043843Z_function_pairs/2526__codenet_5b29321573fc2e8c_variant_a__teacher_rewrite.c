/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2526
 * Dataset record id: teacher::codenet_5b29321573fc2e8c_variant_a::grounded_direct_v1
 * sample_id: codenet_5b29321573fc2e8c_variant_a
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
int pivot_normalize_eliminate(double *mat, double *rhs, int n, int col, double eps) {
    if (mat == 0 || rhs == 0 || n <= 0 || col < 0 || col >= n) {
        return -1;
    }

    if (eps < 0.0) {
        eps = -eps;
    }

    int pivot = col;
    double max_abs = mat[col * n + col];
    if (max_abs < 0.0) {
        max_abs = -max_abs;
    }

    for (int r = col + 1; r < n; ++r) {
        double v = mat[r * n + col];
        if (v < 0.0) {
            v = -v;
        }
        if (v > max_abs) {
            max_abs = v;
            pivot = r;
        }
    }

    if (max_abs <= eps) {
        return -1;
    }

    if (pivot != col) {
        for (int c = col; c < n; ++c) {
            double t = mat[col * n + c];
            mat[col * n + c] = mat[pivot * n + c];
            mat[pivot * n + c] = t;
        }
        double tv = rhs[col];
        rhs[col] = rhs[pivot];
        rhs[pivot] = tv;
    }

    double diag = mat[col * n + col];
    if (diag < 0.0 && -diag <= eps) {
        return -1;
    }
    if (diag >= 0.0 && diag <= eps) {
        return -1;
    }

    for (int c = col; c < n; ++c) {
        mat[col * n + c] /= diag;
    }
    rhs[col] /= diag;
    mat[col * n + col] = 1.0;

    for (int r = col + 1; r < n; ++r) {
        double factor = mat[r * n + col];
        if (factor == 0.0) {
            continue;
        }
        mat[r * n + col] = 0.0;
        for (int c = col + 1; c < n; ++c) {
            mat[r * n + c] -= factor * mat[col * n + c];
        }
        rhs[r] -= factor * rhs[col];
    }

    return pivot;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int pivot_normalize_eliminate(double *mat, double *rhs, int n, int col, double eps)
{
    if (mat == 0 || rhs == 0 || n <= 0 || col < 0 || col >= n) {
        return -1;
    }

    if (eps < 0.0) {
        eps = -eps;
    }

    const size_t nn = (size_t)n;
    const size_t col_s = (size_t)col;

    int pivot = col;
    double max_abs = mat[col_s * nn + col_s];
    if (max_abs < 0.0) {
        max_abs = -max_abs;
    }

    for (int r = col + 1; r < n; ++r) {
        double v = mat[(size_t)r * nn + col_s];
        if (v < 0.0) {
            v = -v;
        }
        if (v > max_abs) {
            max_abs = v;
            pivot = r;
        }
    }

    if (max_abs <= eps) {
        return -1;
    }

    double *row_col = mat + col_s * nn;

    if (pivot != col) {
        double *row_pivot = mat + (size_t)pivot * nn;
        int c = col;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
            vfloat64m1_t vtop = __riscv_vle64_v_f64m1(row_col + c, vl);
            vfloat64m1_t vpiv = __riscv_vle64_v_f64m1(row_pivot + c, vl);
            __riscv_vse64_v_f64m1(row_col + c, vpiv, vl);
            __riscv_vse64_v_f64m1(row_pivot + c, vtop, vl);
            c += (int)vl;
        }

        double tv = rhs[col];
        rhs[col] = rhs[pivot];
        rhs[pivot] = tv;
    }

    double diag = row_col[col];
    if (diag < 0.0 && -diag <= eps) {
        return -1;
    }
    if (diag >= 0.0 && diag <= eps) {
        return -1;
    }

    {
        int c = col;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
            vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row_col + c, vl);
            vrow = __riscv_vfdiv_vf_f64m1(vrow, diag, vl);
            __riscv_vse64_v_f64m1(row_col + c, vrow, vl);
            c += (int)vl;
        }
    }

    rhs[col] /= diag;
    row_col[col] = 1.0;

    const double rhs_col = rhs[col];

    for (int r = col + 1; r < n; ++r) {
        double *row_r = mat + (size_t)r * nn;
        double factor = row_r[col];
        if (factor == 0.0) {
            continue;
        }

        row_r[col] = 0.0;
        int c = col + 1;
        while (c < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
            vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_r + c, vl);
            vfloat64m1_t vc = __riscv_vle64_v_f64m1(row_col + c, vl);
            vfloat64m1_t vtmp = __riscv_vfmul_vf_f64m1(vc, factor, vl);
            vr = __riscv_vfsub_vv_f64m1(vr, vtmp, vl);
            __riscv_vse64_v_f64m1(row_r + c, vr, vl);
            c += (int)vl;
        }

        rhs[r] -= factor * rhs_col;
    }

    return pivot;
}
