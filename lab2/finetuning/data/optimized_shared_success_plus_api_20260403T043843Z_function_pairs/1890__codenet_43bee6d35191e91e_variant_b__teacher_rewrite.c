/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1890
 * Dataset record id: teacher::codenet_43bee6d35191e91e_variant_b::grounded_direct_v1
 * sample_id: codenet_43bee6d35191e91e_variant_b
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
int solve_linear_system_gj(int n, const double a[n][n], const double b[n], double x[n]) {
    if (n <= 0) return -1;

    double aug[n][n + 1];

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[i][j] = a[i][j];
        }
        aug[i][n] = b[i];
    }

    for (int col = 0; col < n; ++col) {
        int pivot_row = col;
        double best = aug[col][col] >= 0.0 ? aug[col][col] : -aug[col][col];

        for (int row = col + 1; row < n; ++row) {
            double v = aug[row][col] >= 0.0 ? aug[row][col] : -aug[row][col];
            if (v > best) {
                best = v;
                pivot_row = row;
            }
        }

        if (best < 1e-12) return -1;

        if (pivot_row != col) {
            for (int k = col; k <= n; ++k) {
                double tmp = aug[col][k];
                aug[col][k] = aug[pivot_row][k];
                aug[pivot_row][k] = tmp;
            }
        }

        double inv_pivot = 1.0 / aug[col][col];
        for (int k = col; k <= n; ++k) {
            aug[col][k] *= inv_pivot;
        }

        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            double factor = aug[row][col];
            if (factor == 0.0) continue;

            for (int k = col; k <= n; ++k) {
                aug[row][k] -= factor * aug[col][k];
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        x[i] = aug[i][n];
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_linear_system_gj(int n, const double a[n][n], const double b[n], double x[n])
{
    if (n <= 0) return -1;

    double aug[n][n + 1];

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(&a[i][j], vl);
            __riscv_vse64_v_f64m1(&aug[i][j], v, vl);
            j += (int)vl;
        }
        aug[i][n] = b[i];
    }

    for (int col = 0; col < n; ++col) {
        int pivot_row = col;
        double best = aug[col][col] >= 0.0 ? aug[col][col] : -aug[col][col];

        for (int row = col + 1; row < n; ++row) {
            double v = aug[row][col] >= 0.0 ? aug[row][col] : -aug[row][col];
            if (v > best) {
                best = v;
                pivot_row = row;
            }
        }

        if (best < 1e-12) return -1;

        if (pivot_row != col) {
            for (int k = col; k <= n; ++k) {
                double tmp = aug[col][k];
                aug[col][k] = aug[pivot_row][k];
                aug[pivot_row][k] = tmp;
            }
        }

        {
            double inv_pivot = 1.0 / aug[col][col];
            int k = col;
            while (k <= n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - k));
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(&aug[col][k], vl);
                vp = __riscv_vfmul_vf_f64m1(vp, inv_pivot, vl);
                __riscv_vse64_v_f64m1(&aug[col][k], vp, vl);
                k += (int)vl;
            }
        }

        for (int row = 0; row < n; ++row) {
            if (row == col) continue;
            double factor = aug[row][col];
            if (factor == 0.0) continue;

            int k = col;
            const double neg_factor = -factor;
            while (k <= n) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n + 1 - k));
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(&aug[col][k], vl);
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(&aug[row][k], vl);
                vr = __riscv_vfmacc_vf_f64m1(vr, neg_factor, vp, vl);
                __riscv_vse64_v_f64m1(&aug[row][k], vr, vl);
                k += (int)vl;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        x[i] = aug[i][n];
    }

    return 0;
}
