/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4119
 * Dataset record id: teacher::codenet_9e3695c2c683cb35_variant_a::grounded_direct_v1
 * sample_id: codenet_9e3695c2c683cb35_variant_a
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
int solve_linear_system_stride(int n, const double *a, const double *b, double *x, double *scratch, double eps)
{
    if (n <= 0 || a == 0 || b == 0 || x == 0 || scratch == 0) {
        return -2;
    }

    int stride = n + 1;
    double tol = (eps < 0.0) ? -eps : eps;

    for (int i = 0; i < n; ++i) {
        int src = i * n;
        int dst = i * stride;
        for (int j = 0; j < n; ++j) {
            scratch[dst + j] = a[src + j];
        }
        scratch[dst + n] = b[i];
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = scratch[col * stride + col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int row = col + 1; row < n; ++row) {
            double v = scratch[row * stride + col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs <= tol) {
            return -1;
        }

        if (pivot != col) {
            int row_a = col * stride;
            int row_b = pivot * stride;
            for (int j = 0; j <= n; ++j) {
                double tmp = scratch[row_a + j];
                scratch[row_a + j] = scratch[row_b + j];
                scratch[row_b + j] = tmp;
            }
        }

        int pivot_off = col * stride;
        double pivot_val = scratch[pivot_off + col];
        if (pivot_val < tol && pivot_val > -tol) {
            return -1;
        }

        double inv_pivot = 1.0 / pivot_val;
        for (int j = col; j <= n; ++j) {
            scratch[pivot_off + j] *= inv_pivot;
        }

        for (int row = col + 1; row < n; ++row) {
            int row_off = row * stride;
            double factor = scratch[row_off + col];
            if (factor < tol && factor > -tol) {
                scratch[row_off + col] = 0.0;
                continue;
            }

            scratch[row_off + col] = 0.0;
            for (int j = col + 1; j <= n; ++j) {
                scratch[row_off + j] -= factor * scratch[pivot_off + j];
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        int row_off = i * stride;
        double acc = scratch[row_off + n];
        for (int j = i + 1; j < n; ++j) {
            acc -= scratch[row_off + j] * x[j];
        }
        x[i] = acc;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_linear_system_stride(int n, const double *a, const double *b, double *x, double *scratch, double eps)
{
    if (n <= 0 || a == 0 || b == 0 || x == 0 || scratch == 0) {
        return -2;
    }

    int stride = n + 1;
    double tol = (eps < 0.0) ? -eps : eps;

    for (int i = 0; i < n; ++i) {
        const double *src = a + (ptrdiff_t)i * n;
        double *dst = scratch + (ptrdiff_t)i * stride;
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(src + j, vl);
            __riscv_vse64_v_f64m1(dst + j, v, vl);
            j += (int)vl;
        }
        dst[n] = b[i];
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = scratch[col * stride + col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int row = col + 1; row < n; ++row) {
            double v = scratch[row * stride + col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs <= tol) {
            return -1;
        }

        if (pivot != col) {
            double *row_a = scratch + (ptrdiff_t)col * stride;
            double *row_b = scratch + (ptrdiff_t)pivot * stride;
            int j = 0;
            while (j < stride) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(stride - j));
                vfloat64m1_t va = __riscv_vle64_v_f64m1(row_a + j, vl);
                vfloat64m1_t vb = __riscv_vle64_v_f64m1(row_b + j, vl);
                __riscv_vse64_v_f64m1(row_a + j, vb, vl);
                __riscv_vse64_v_f64m1(row_b + j, va, vl);
                j += (int)vl;
            }
        }

        int pivot_off = col * stride;
        double pivot_val = scratch[pivot_off + col];
        if (pivot_val < tol && pivot_val > -tol) {
            return -1;
        }

        double inv_pivot = 1.0 / pivot_val;
        double *pivot_row = scratch + pivot_off;
        int jn = col;
        while (jn < stride) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(stride - jn));
            vfloat64m1_t vp = __riscv_vle64_v_f64m1(pivot_row + jn, vl);
            vfloat64m1_t vscaled = __riscv_vfmul_vf_f64m1(vp, inv_pivot, vl);
            __riscv_vse64_v_f64m1(pivot_row + jn, vscaled, vl);
            jn += (int)vl;
        }

        for (int row = col + 1; row < n; ++row) {
            int row_off = row * stride;
            double factor = scratch[row_off + col];
            if (factor < tol && factor > -tol) {
                scratch[row_off + col] = 0.0;
                continue;
            }

            scratch[row_off + col] = 0.0;
            double *row_ptr = scratch + row_off;
            int ju = col + 1;
            while (ju < stride) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(stride - ju));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_ptr + ju, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(pivot_row + ju, vl);
                vfloat64m1_t vm = __riscv_vfmul_vf_f64m1(vp, factor, vl);
                vfloat64m1_t vo = __riscv_vfsub_vv_f64m1(vr, vm, vl);
                __riscv_vse64_v_f64m1(row_ptr + ju, vo, vl);
                ju += (int)vl;
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        const double *row_ptr = scratch + (ptrdiff_t)i * stride;
        double acc = row_ptr[n];

        int j = i + 1;
        if (j < n) {
            size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row_ptr + j, vl);
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + j, vl);
                vacc = __riscv_vfmacc_vv_f64m1(vacc, vrow, vx, vl);
                j += (int)vl;
            }
            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
            acc -= __riscv_vfmv_f_s_f64m1_f64(vred);
        }

        x[i] = acc;
    }

    return 0;
}
