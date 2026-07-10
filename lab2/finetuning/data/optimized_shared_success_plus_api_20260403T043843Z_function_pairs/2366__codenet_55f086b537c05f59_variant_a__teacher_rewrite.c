/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2366
 * Dataset record id: teacher::codenet_55f086b537c05f59_variant_a::grounded_direct_v1
 * sample_id: codenet_55f086b537c05f59_variant_a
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
int weighted_residual_relaxation(const double *A, const double *b, double *x, int n, int max_iter, double tol) {
    if (!A || !b || !x || n <= 0 || max_iter <= 0 || tol < 0.0) {
        return -1;
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        double max_delta = 0.0;

        for (int i = 0; i < n; ++i) {
            const double *row = A + i * n;
            double residual = b[i];

            for (int j = 0; j < n; ++j) {
                if (j != i) {
                    residual -= row[j] * x[j];
                }
            }

            double diag = row[i];
            if (diag > -1e-12 && diag < 1e-12) {
                continue;
            }

            double candidate = residual / diag;
            double delta = candidate - x[i];
            if (delta < 0.0) {
                delta = -delta;
            }

            if ((i & 1) && delta > tol) {
                x[i] = 0.5 * x[i] + 0.5 * candidate;
            } else {
                x[i] = candidate;
            }

            if (delta > max_delta) {
                max_delta = delta;
            }
        }

        if (max_delta <= tol) {
            return iter + 1;
        }
    }

    return max_iter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_residual_relaxation(const double *A, const double *b, double *x, int n, int max_iter, double tol) {
    if (!A || !b || !x || n <= 0 || max_iter <= 0 || tol < 0.0) {
        return -1;
    }

    const size_t n_sz = (size_t)n;

    for (int iter = 0; iter < max_iter; ++iter) {
        double max_delta = 0.0;

        for (int i = 0; i < n; ++i) {
            const double *row = A + (size_t)i * n_sz;
            const double diag = row[i];
            if (diag > -1e-12 && diag < 1e-12) {
                continue;
            }

            size_t vlmax = __riscv_vsetvl_e64m1(n_sz);
            vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

            size_t j = 0;
            while (j < n_sz) {
                size_t vl = __riscv_vsetvl_e64m1(n_sz - j);
                vfloat64m1_t vrow = __riscv_vle64_v_f64m1(row + j, vl);
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + j, vl);
                vsum = __riscv_vfmacc_vv_f64m1(vsum, vrow, vx, vl);
                j += vl;
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
            const double sum_all = __riscv_vfmv_f_s_f64m1_f64(vred);

            const double residual = b[i] - sum_all + diag * x[i];
            const double candidate = residual / diag;
            double delta = candidate - x[i];
            if (delta < 0.0) {
                delta = -delta;
            }

            if ((i & 1) && delta > tol) {
                x[i] = 0.5 * x[i] + 0.5 * candidate;
            } else {
                x[i] = candidate;
            }

            if (delta > max_delta) {
                max_delta = delta;
            }
        }

        if (max_delta <= tol) {
            return iter + 1;
        }
    }

    return max_iter;
}
