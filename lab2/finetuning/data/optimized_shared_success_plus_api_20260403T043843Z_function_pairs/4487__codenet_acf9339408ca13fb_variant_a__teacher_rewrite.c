/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4487
 * Dataset record id: teacher::codenet_acf9339408ca13fb_variant_a::grounded_direct_v1
 * sample_id: codenet_acf9339408ca13fb_variant_a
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
int solve_system_pivoted_stride(double *a, const double *b, double *x, int n, int stride, double eps) {
    if (!a || !b || !x || n <= 0 || stride < n) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        x[i] = b[i];
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = a[col * stride + col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int row = col + 1; row < n; ++row) {
            double v = a[row * stride + col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs <= eps) {
            return -2;
        }

        if (pivot != col) {
            for (int k = 0; k < n; ++k) {
                double tmp = a[col * stride + k];
                a[col * stride + k] = a[pivot * stride + k];
                a[pivot * stride + k] = tmp;
            }
            double tx = x[col];
            x[col] = x[pivot];
            x[pivot] = tx;
        }

        double diag = a[col * stride + col];
        for (int row = col + 1; row < n; ++row) {
            double factor = a[row * stride + col] / diag;
            a[row * stride + col] = 0.0;
            if (factor != 0.0) {
                for (int k = col + 1; k < n; ++k) {
                    a[row * stride + k] -= factor * a[col * stride + k];
                }
                x[row] -= factor * x[col];
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double sum = x[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= a[i * stride + j] * x[j];
        }

        double diag = a[i * stride + i];
        double abs_diag = (diag < 0.0) ? -diag : diag;
        if (abs_diag <= eps) {
            return -3;
        }
        x[i] = sum / diag;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_system_pivoted_stride(double *a, const double *b, double *x, int n, int stride, double eps)
{
    if (!a || !b || !x || n <= 0 || stride < n) {
        return -1;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);
        __riscv_vse64_v_f64m1(x + i, vb, vl);
        i += (int)vl;
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = a[col * stride + col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int row = col + 1; row < n; ++row) {
            double v = a[row * stride + col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs <= eps) {
            return -2;
        }

        if (pivot != col) {
            double *row_col = a + col * stride;
            double *row_piv = a + pivot * stride;
            for (int k = 0; k < n;) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - k));
                vfloat64m1_t vc = __riscv_vle64_v_f64m1(row_col + k, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(row_piv + k, vl);
                __riscv_vse64_v_f64m1(row_col + k, vp, vl);
                __riscv_vse64_v_f64m1(row_piv + k, vc, vl);
                k += (int)vl;
            }
            double tx = x[col];
            x[col] = x[pivot];
            x[pivot] = tx;
        }

        double *col_row = a + col * stride;
        double diag = col_row[col];

        for (int row = col + 1; row < n; ++row) {
            double *row_ptr = a + row * stride;
            double factor = row_ptr[col] / diag;
            row_ptr[col] = 0.0;

            if (factor != 0.0) {
                for (int k = col + 1; k < n;) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - k));
                    vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_ptr + k, vl);
                    vfloat64m1_t vc = __riscv_vle64_v_f64m1(col_row + k, vl);
                    vfloat64m1_t vm = __riscv_vfmul_vf_f64m1(vc, factor, vl);
                    vfloat64m1_t vn = __riscv_vfsub_vv_f64m1(vr, vm, vl);
                    __riscv_vse64_v_f64m1(row_ptr + k, vn, vl);
                    k += (int)vl;
                }
                x[row] -= factor * x[col];
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double sum = x[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= a[i * stride + j] * x[j];
        }

        double diag = a[i * stride + i];
        double abs_diag = (diag < 0.0) ? -diag : diag;
        if (abs_diag <= eps) {
            return -3;
        }
        x[i] = sum / diag;
    }

    return 0;
}
