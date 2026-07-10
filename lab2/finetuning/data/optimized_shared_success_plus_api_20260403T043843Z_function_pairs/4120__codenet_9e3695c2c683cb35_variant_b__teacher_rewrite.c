/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4120
 * Dataset record id: teacher::codenet_9e3695c2c683cb35_variant_b::grounded_direct_v1
 * sample_id: codenet_9e3695c2c683cb35_variant_b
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
int solve_linear_system_scalar(const double *a, const double *b, double *x, double *aug, int n, double eps)
{
    if (!a || !b || !x || !aug || n <= 0 || eps < 0.0) {
        return 0;
    }

    int stride = n + 1;
    for (int i = 0; i < n; ++i) {
        const double *src = a + i * n;
        double *dst = aug + i * stride;
        for (int j = 0; j < n; ++j) {
            dst[j] = src[j];
        }
        dst[n] = b[i];
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double pivot_abs = aug[k * stride + k];
        if (pivot_abs < 0.0) pivot_abs = -pivot_abs;

        for (int r = k + 1; r < n; ++r) {
            double v = aug[r * stride + k];
            if (v < 0.0) v = -v;
            if (v > pivot_abs) {
                pivot_abs = v;
                pivot = r;
            }
        }

        if (pivot_abs <= eps) {
            return 0;
        }

        if (pivot != k) {
            double *row_k = aug + k * stride;
            double *row_p = aug + pivot * stride;
            for (int c = k; c <= n; ++c) {
                double tmp = row_k[c];
                row_k[c] = row_p[c];
                row_p[c] = tmp;
            }
        }

        double *pivot_row = aug + k * stride;
        for (int r = k + 1; r < n; ++r) {
            double *row = aug + r * stride;
            double factor = row[k] / pivot_row[k];
            row[k] = 0.0;

            int c = k + 1;
            for (; c + 3 <= n; c += 4) {
                row[c]     -= factor * pivot_row[c];
                row[c + 1] -= factor * pivot_row[c + 1];
                row[c + 2] -= factor * pivot_row[c + 2];
                row[c + 3] -= factor * pivot_row[c + 3];
            }
            for (; c <= n; ++c) {
                row[c] -= factor * pivot_row[c];
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        const double *row = aug + i * stride;
        double rhs = row[n];
        for (int c = i + 1; c < n; ++c) {
            rhs -= row[c] * x[c];
        }

        double diag_abs = row[i];
        if (diag_abs < 0.0) diag_abs = -diag_abs;
        if (diag_abs <= eps) {
            return 0;
        }

        x[i] = rhs / row[i];
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_linear_system_scalar(const double *a, const double *b, double *x, double *aug, int n, double eps)
{
    if (!a || !b || !x || !aug || n <= 0 || eps < 0.0) {
        return 0;
    }

    int stride = n + 1;
    for (int i = 0; i < n; ++i) {
        const double *src = a + (ptrdiff_t)i * n;
        double *dst = aug + (ptrdiff_t)i * stride;
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(src + j, vl);
            __riscv_vse64_v_f64m1(dst + j, v, vl);
            j += (int)vl;
        }
        dst[n] = b[i];
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double pivot_abs = aug[(ptrdiff_t)k * stride + k];
        if (pivot_abs < 0.0) pivot_abs = -pivot_abs;

        for (int r = k + 1; r < n; ++r) {
            double v = aug[(ptrdiff_t)r * stride + k];
            if (v < 0.0) v = -v;
            if (v > pivot_abs) {
                pivot_abs = v;
                pivot = r;
            }
        }

        if (pivot_abs <= eps) {
            return 0;
        }

        if (pivot != k) {
            double *row_k = aug + (ptrdiff_t)k * stride;
            double *row_p = aug + (ptrdiff_t)pivot * stride;
            int c = k;
            while (c <= n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - c));
                vfloat64m1_t vk = __riscv_vle64_v_f64m1(row_k + c, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(row_p + c, vl);
                __riscv_vse64_v_f64m1(row_k + c, vp, vl);
                __riscv_vse64_v_f64m1(row_p + c, vk, vl);
                c += (int)vl;
            }
        }

        double *pivot_row = aug + (ptrdiff_t)k * stride;
        double pivot_val = pivot_row[k];

        for (int r = k + 1; r < n; ++r) {
            double *row = aug + (ptrdiff_t)r * stride;
            double factor = row[k] / pivot_val;
            row[k] = 0.0;

            int c = k + 1;
            while (c <= n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - c));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(row + c, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(pivot_row + c, vl);
                vfloat64m1_t vm = __riscv_vfmul_vf_f64m1(vp, factor, vl);
                vfloat64m1_t vo = __riscv_vfsub_vv_f64m1(vr, vm, vl);
                __riscv_vse64_v_f64m1(row + c, vo, vl);
                c += (int)vl;
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        const double *row = aug + (ptrdiff_t)i * stride;
        double rhs = row[n];
        int c = i + 1;
        if (c < n) {
            size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - c));
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            while (c < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
                vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row + c, vl);
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + c, vl);
                vfloat64m1_t vprod = __riscv_vfmul_vv_f64m1(vrow, vx, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, vprod, vl);
                c += (int)vl;
            }
            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
            rhs -= __riscv_vfmv_f_s_f64m1_f64(vred);
        }

        double diag_abs = row[i];
        if (diag_abs < 0.0) diag_abs = -diag_abs;
        if (diag_abs <= eps) {
            return 0;
        }

        x[i] = rhs / row[i];
    }

    return 1;
}
