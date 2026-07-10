/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6600
 * Dataset record id: teacher::codenet_21a6e4b58f049b5e_variant_b::typed_lane_retry_v1
 * sample_id: codenet_21a6e4b58f049b5e_variant_b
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
int solve_linear_system_blocked(int n, double a[n][n], const double b[n], double x[n]) {
    const double eps = 1e-12;
    if (n <= 0) {
        return 0;
    }

    double rhs[n];
    for (int i = 0; i < n; ++i) {
        rhs[i] = b[i];
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double pivot_abs = a[k][k] < 0.0 ? -a[k][k] : a[k][k];

        for (int i = k + 1; i < n; ++i) {
            double v = a[i][k];
            double av = v < 0.0 ? -v : v;
            if (av > pivot_abs) {
                pivot_abs = av;
                pivot = i;
            }
        }

        if (pivot_abs <= eps) {
            return 0;
        }

        if (pivot != k) {
            for (int j = k; j < n; ++j) {
                double tmp = a[k][j];
                a[k][j] = a[pivot][j];
                a[pivot][j] = tmp;
            }
            double tmp_rhs = rhs[k];
            rhs[k] = rhs[pivot];
            rhs[pivot] = tmp_rhs;
        }

        double inv_diag = 1.0 / a[k][k];
        for (int i = k + 1; i < n; ++i) {
            double factor = a[i][k] * inv_diag;
            a[i][k] = 0.0;

            for (int jb = k + 1; jb < n; jb += 4) {
                int j_end = jb + 4;
                if (j_end > n) {
                    j_end = n;
                }
                for (int j = jb; j < j_end; ++j) {
                    a[i][j] -= factor * a[k][j];
                }
            }

            rhs[i] -= factor * rhs[k];
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double diag = a[i][i];
        double ad = diag < 0.0 ? -diag : diag;
        if (ad <= eps) {
            return 0;
        }

        double sum = rhs[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / diag;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_linear_system_blocked(int n, double a[n][n], const double b[n], double x[n])
{
    const double eps = 1e-12;
    if (n <= 0) {
        return 0;
    }

    double rhs[n];
    for (int i = 0; i < n; ++i) {
        rhs[i] = b[i];
    }

    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double pivot_abs = a[k][k] < 0.0 ? -a[k][k] : a[k][k];

        for (int i = k + 1; i < n; ++i) {
            double v = a[i][k];
            double av = v < 0.0 ? -v : v;
            if (av > pivot_abs) {
                pivot_abs = av;
                pivot = i;
            }
        }

        if (pivot_abs <= eps) {
            return 0;
        }

        if (pivot != k) {
            int j = k;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t row_k = __riscv_vle64_v_f64m1(&a[k][j], vl);
                vfloat64m1_t row_p = __riscv_vle64_v_f64m1(&a[pivot][j], vl);
                __riscv_vse64_v_f64m1(&a[k][j], row_p, vl);
                __riscv_vse64_v_f64m1(&a[pivot][j], row_k, vl);
                j += (int)vl;
            }
            double tmp_rhs = rhs[k];
            rhs[k] = rhs[pivot];
            rhs[pivot] = tmp_rhs;
        }

        double inv_diag = 1.0 / a[k][k];
        for (int i = k + 1; i < n; ++i) {
            double factor = a[i][k] * inv_diag;
            a[i][k] = 0.0;
            const double neg_factor = -factor;

            int j = k + 1;
            while (j < n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t row_i = __riscv_vle64_v_f64m1(&a[i][j], vl);
                vfloat64m1_t row_k = __riscv_vle64_v_f64m1(&a[k][j], vl);
                vfloat64m1_t row_out = __riscv_vfmacc_vf_f64m1(row_i, neg_factor, row_k, vl);
                __riscv_vse64_v_f64m1(&a[i][j], row_out, vl);
                j += (int)vl;
            }

            rhs[i] -= factor * rhs[k];
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double diag = a[i][i];
        double ad = diag < 0.0 ? -diag : diag;
        if (ad <= eps) {
            return 0;
        }

        const size_t vlmax = __riscv_vsetvlmax_e64m1();
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int j = i + 1;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t va = __riscv_vle64_v_f64m1(&a[i][j], vl);
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(&x[j], vl);
            vacc = __riscv_vfmacc_vv_f64m1(vacc, va, vx, vl);
            j += (int)vl;
        }

        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vdot = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vinit, vlmax);
        const double dot = __riscv_vfmv_f_s_f64m1_f64(vdot);

        x[i] = (rhs[i] - dot) / diag;
    }

    return 1;
}
