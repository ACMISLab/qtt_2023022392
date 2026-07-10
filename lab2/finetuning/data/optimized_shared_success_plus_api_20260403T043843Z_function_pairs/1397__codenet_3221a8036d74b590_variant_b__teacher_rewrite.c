/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1397
 * Dataset record id: teacher::codenet_3221a8036d74b590_variant_b::grounded_direct_v1
 * sample_id: codenet_3221a8036d74b590_variant_b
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
int solve_linear_system_blocked(int n, const double a[n][n], const double b[n], double x[n]) {
    if (n <= 0) {
        return 0;
    }

    double aug[n][n + 1];
    const double eps = 1e-12;

    for (int i = 0; i < n; ++i) {
        double row_scale = 0.0;
        for (int j = 0; j < n; ++j) {
            double v = a[i][j];
            double av = (v < 0.0) ? -v : v;
            if (av > row_scale) {
                row_scale = av;
            }
            aug[i][j] = v;
        }
        aug[i][n] = b[i];

        if (row_scale > eps) {
            double inv = 1.0 / row_scale;
            for (int j = 0; j <= n; ++j) {
                aug[i][j] *= inv;
            }
        }
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double best = aug[col][col];
        if (best < 0.0) {
            best = -best;
        }

        for (int row = col + 1; row < n; ++row) {
            double v = aug[row][col];
            double av = (v < 0.0) ? -v : v;
            if (av > best) {
                best = av;
                pivot = row;
            }
        }

        if (best < eps) {
            return 0;
        }

        if (pivot != col) {
            for (int j = col; j <= n; ++j) {
                double tmp = aug[col][j];
                aug[col][j] = aug[pivot][j];
                aug[pivot][j] = tmp;
            }
        }

        double diag = aug[col][col];
        for (int j = col; j <= n; ++j) {
            aug[col][j] /= diag;
        }

        for (int row = col + 1; row < n; ++row) {
            double factor = aug[row][col];
            aug[row][col] = 0.0;

            int k = col + 1;
            for (; k + 3 <= n; k += 4) {
                aug[row][k]     -= factor * aug[col][k];
                aug[row][k + 1] -= factor * aug[col][k + 1];
                aug[row][k + 2] -= factor * aug[col][k + 2];
                aug[row][k + 3] -= factor * aug[col][k + 3];
            }
            for (; k <= n; ++k) {
                aug[row][k] -= factor * aug[col][k];
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double rhs = aug[i][n];
        for (int j = i + 1; j < n; ++j) {
            rhs -= aug[i][j] * x[j];
        }
        x[i] = rhs;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_linear_system_blocked(int n, const double a[n][n], const double b[n], double x[n])
{
    if (n <= 0) {
        return 0;
    }

    double aug[n][n + 1];
    const double eps = 1e-12;

    for (int i = 0; i < n; ++i) {
        double row_scale = 0.0;

        const double *src = &a[i][0];
        double *dst = &aug[i][0];

        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(src + j, vl);
            __riscv_vse64_v_f64m1(dst + j, v, vl);
            j += (int)vl;
        }

        for (int jj = 0; jj < n; ++jj) {
            double v = aug[i][jj];
            double av = (v < 0.0) ? -v : v;
            if (av > row_scale) row_scale = av;
        }

        aug[i][n] = b[i];

        if (row_scale > eps) {
            double inv = 1.0 / row_scale;
            int jj = 0;
            const int len = n + 1;
            while (jj < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - jj));
                vfloat64m1_t v = __riscv_vle64_v_f64m1(dst + jj, vl);
                v = __riscv_vfmul_vf_f64m1(v, inv, vl);
                __riscv_vse64_v_f64m1(dst + jj, v, vl);
                jj += (int)vl;
            }
        }
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double best = aug[col][col];
        if (best < 0.0) best = -best;

        for (int row = col + 1; row < n; ++row) {
            double v = aug[row][col];
            double av = (v < 0.0) ? -v : v;
            if (av > best) {
                best = av;
                pivot = row;
            }
        }

        if (best < eps) {
            return 0;
        }

        if (pivot != col) {
            double *r0 = &aug[col][col];
            double *r1 = &aug[pivot][col];
            int len = (n - col) + 1;
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
                vfloat64m1_t v0 = __riscv_vle64_v_f64m1(r0 + off, vl);
                vfloat64m1_t v1 = __riscv_vle64_v_f64m1(r1 + off, vl);
                __riscv_vse64_v_f64m1(r0 + off, v1, vl);
                __riscv_vse64_v_f64m1(r1 + off, v0, vl);
                off += (int)vl;
            }
        }

        double diag = aug[col][col];
        double invdiag = 1.0 / diag;

        {
            double *r = &aug[col][col];
            int len = (n - col) + 1;
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
                vfloat64m1_t v = __riscv_vle64_v_f64m1(r + off, vl);
                v = __riscv_vfmul_vf_f64m1(v, invdiag, vl);
                __riscv_vse64_v_f64m1(r + off, v, vl);
                off += (int)vl;
            }
        }

        for (int row = col + 1; row < n; ++row) {
            double factor = aug[row][col];
            double neg_factor = -factor;
            aug[row][col] = 0.0;

            double *dst = &aug[row][col + 1];
            const double *src = &aug[col][col + 1];
            const int len = (n - (col + 1)) + 1; /* includes RHS column */

            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(dst + off, vl);
                vfloat64m1_t vc = __riscv_vle64_v_f64m1(src + off, vl);
                vr = __riscv_vfmacc_vf_f64m1(vr, neg_factor, vc, vl);
                __riscv_vse64_v_f64m1(dst + off, vr, vl);
                off += (int)vl;
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double rhs = aug[i][n];
        for (int j = i + 1; j < n; ++j) {
            rhs -= aug[i][j] * x[j];
        }
        x[i] = rhs;
    }

    return 1;
}
