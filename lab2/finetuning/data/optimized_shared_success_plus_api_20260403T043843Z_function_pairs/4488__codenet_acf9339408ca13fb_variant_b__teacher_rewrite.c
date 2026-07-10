/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4488
 * Dataset record id: teacher::codenet_acf9339408ca13fb_variant_b::grounded_direct_v1
 * sample_id: codenet_acf9339408ca13fb_variant_b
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
int solve_linear_system_partial_pivot(int n, const double a[n][n], const double b[n], double x[n]) {
    if (n <= 0) {
        return 0;
    }

    const double eps = 1e-12;
    double m[n][n];
    double rhs[n];

    for (int i = 0; i < n; ++i) {
        rhs[i] = b[i];
        for (int j = 0; j < n; ++j) {
            m[i][j] = a[i][j];
        }
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double max_abs = m[k][k] < 0.0 ? -m[k][k] : m[k][k];

        for (int i = k + 1; i < n; ++i) {
            double v = m[i][k] < 0.0 ? -m[i][k] : m[i][k];
            if (v > max_abs) {
                max_abs = v;
                pivot = i;
            }
        }

        if (max_abs < eps) {
            return 0;
        }

        if (pivot != k) {
            for (int j = k; j < n; ++j) {
                double tmp = m[k][j];
                m[k][j] = m[pivot][j];
                m[pivot][j] = tmp;
            }
            double t = rhs[k];
            rhs[k] = rhs[pivot];
            rhs[pivot] = t;
        }

        double diag = m[k][k];
        for (int i = k + 1; i < n; ++i) {
            double factor = m[i][k] / diag;
            m[i][k] = 0.0;
            for (int j = k + 1; j < n; ++j) {
                m[i][j] -= factor * m[k][j];
            }
            rhs[i] -= factor * rhs[k];
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double sum = rhs[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= m[i][j] * x[j];
        }

        double diag_abs = m[i][i] < 0.0 ? -m[i][i] : m[i][i];
        if (diag_abs < eps) {
            return 0;
        }
        x[i] = sum / m[i][i];
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_linear_system_partial_pivot(int n, const double a[n][n], const double b[n], double x[n])
{
    if (n <= 0) {
        return 0;
    }

    const double eps = 1e-12;
    double m[n][n];
    double rhs[n];

    for (int i = 0; i < n; ++i) {
        rhs[i] = b[i];
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(&a[i][j], vl);
            __riscv_vse64_v_f64m1(&m[i][j], va, vl);
            j += (int)vl;
        }
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double max_abs = m[k][k] < 0.0 ? -m[k][k] : m[k][k];

        for (int i = k + 1; i < n; ++i) {
            double v = m[i][k] < 0.0 ? -m[i][k] : m[i][k];
            if (v > max_abs) {
                max_abs = v;
                pivot = i;
            }
        }

        if (max_abs < eps) {
            return 0;
        }

        if (pivot != k) {
            int j = k;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t vk = __riscv_vle64_v_f64m1(&m[k][j], vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(&m[pivot][j], vl);
                __riscv_vse64_v_f64m1(&m[k][j], vp, vl);
                __riscv_vse64_v_f64m1(&m[pivot][j], vk, vl);
                j += (int)vl;
            }
            double t = rhs[k];
            rhs[k] = rhs[pivot];
            rhs[pivot] = t;
        }

        double diag = m[k][k];
        for (int i = k + 1; i < n; ++i) {
            double factor = m[i][k] / diag;
            m[i][k] = 0.0;

            int j = k + 1;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t vi = __riscv_vle64_v_f64m1(&m[i][j], vl);
                vfloat64m1_t vk = __riscv_vle64_v_f64m1(&m[k][j], vl);
                vi = __riscv_vfmacc_vf_f64m1(vi, -factor, vk, vl);
                __riscv_vse64_v_f64m1(&m[i][j], vi, vl);
                j += (int)vl;
            }

            rhs[i] -= factor * rhs[k];
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double sum = rhs[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= m[i][j] * x[j];
        }

        double diag_abs = m[i][i] < 0.0 ? -m[i][i] : m[i][i];
        if (diag_abs < eps) {
            return 0;
        }
        x[i] = sum / m[i][i];
    }

    return 1;
}
