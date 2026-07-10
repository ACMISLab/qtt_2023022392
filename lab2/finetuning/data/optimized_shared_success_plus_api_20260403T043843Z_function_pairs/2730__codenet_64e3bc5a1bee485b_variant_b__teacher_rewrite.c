/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2730
 * Dataset record id: teacher::codenet_64e3bc5a1bee485b_variant_b::grounded_direct_v1
 * sample_id: codenet_64e3bc5a1bee485b_variant_b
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
int solve_augmented_system(const double *mat, const double *rhs, int n, double *x, double *aug, double eps) {
    int i, j, col, row, pivot;
    int stride;

    if (!mat || !rhs || !x || !aug || n <= 0 || eps <= 0.0) {
        return 0;
    }

    stride = n + 1;

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            aug[i * stride + j] = mat[i * n + j];
        }
        aug[i * stride + n] = rhs[i];
    }

    for (col = 0; col < n; ++col) {
        double max_abs = aug[col * stride + col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }
        pivot = col;

        for (row = col + 1; row < n; ++row) {
            double v = aug[row * stride + col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs <= eps) {
            return 0;
        }

        if (pivot != col) {
            for (j = col; j <= n; ++j) {
                double tmp = aug[col * stride + j];
                aug[col * stride + j] = aug[pivot * stride + j];
                aug[pivot * stride + j] = tmp;
            }
        }

        for (row = col + 1; row < n; ++row) {
            double pivot_val = aug[col * stride + col];
            double factor = aug[row * stride + col] / pivot_val;
            aug[row * stride + col] = 0.0;
            for (j = col + 1; j <= n; ++j) {
                aug[row * stride + j] -= factor * aug[col * stride + j];
            }
        }
    }

    for (i = n - 1; i >= 0; --i) {
        double diag = aug[i * stride + i];
        double sum = aug[i * stride + n];

        if (diag < eps && diag > -eps) {
            return 0;
        }

        for (j = i + 1; j < n; ++j) {
            sum -= aug[i * stride + j] * x[j];
        }
        x[i] = sum / diag;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_augmented_system(const double *mat, const double *rhs, int n, double *x, double *aug, double eps)
{
    int i, j, col, row, pivot;
    int stride;

    if (!mat || !rhs || !x || !aug || n <= 0 || eps <= 0.0) {
        return 0;
    }

    stride = n + 1;
    const size_t n_u = (size_t)n;
    const size_t stride_u = (size_t)stride;

    for (i = 0; i < n; ++i) {
        const double *mat_row = mat + (size_t)i * n_u;
        double *aug_row = aug + (size_t)i * stride_u;
        j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1(n_u - (size_t)j);
            vfloat64m1_t vmat = __riscv_vle64_v_f64m1(mat_row + j, vl);
            __riscv_vse64_v_f64m1(aug_row + j, vmat, vl);
            j += (int)vl;
        }
        aug_row[n] = rhs[i];
    }

    for (col = 0; col < n; ++col) {
        double *aug_col_row = aug + (size_t)col * stride_u;
        double max_abs = aug_col_row[col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }
        pivot = col;

        for (row = col + 1; row < n; ++row) {
            double v = aug[(size_t)row * stride_u + (size_t)col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs <= eps) {
            return 0;
        }

        if (pivot != col) {
            double *aug_piv_row = aug + (size_t)pivot * stride_u;
            j = col;
            while (j <= n) {
                size_t vl = __riscv_vsetvl_e64m1(n_u + 1 - (size_t)j);
                vfloat64m1_t vcol = __riscv_vle64_v_f64m1(aug_col_row + j, vl);
                vfloat64m1_t vpiv = __riscv_vle64_v_f64m1(aug_piv_row + j, vl);
                __riscv_vse64_v_f64m1(aug_col_row + j, vpiv, vl);
                __riscv_vse64_v_f64m1(aug_piv_row + j, vcol, vl);
                j += (int)vl;
            }
        }

        {
            double pivot_val = aug_col_row[col];
            for (row = col + 1; row < n; ++row) {
                double *aug_row = aug + (size_t)row * stride_u;
                double factor = aug_row[col] / pivot_val;
                aug_row[col] = 0.0;

                j = col + 1;
                while (j <= n) {
                    size_t vl = __riscv_vsetvl_e64m1(n_u + 1 - (size_t)j);
                    vfloat64m1_t vrow = __riscv_vle64_v_f64m1(aug_row + j, vl);
                    vfloat64m1_t vpiv = __riscv_vle64_v_f64m1(aug_col_row + j, vl);
                    vfloat64m1_t vscaled = __riscv_vfmul_vf_f64m1(vpiv, -factor, vl);
                    vfloat64m1_t vnew = __riscv_vfadd_vv_f64m1(vrow, vscaled, vl);
                    __riscv_vse64_v_f64m1(aug_row + j, vnew, vl);
                    j += (int)vl;
                }
            }
        }
    }

    for (i = n - 1; i >= 0; --i) {
        const double *aug_row = aug + (size_t)i * stride_u;
        double diag = aug_row[i];
        double sum = aug_row[n];

        if (diag < eps && diag > -eps) {
            return 0;
        }

        for (j = i + 1; j < n; ++j) {
            sum -= aug_row[j] * x[j];
        }
        x[i] = sum / diag;
    }

    return 1;
}
