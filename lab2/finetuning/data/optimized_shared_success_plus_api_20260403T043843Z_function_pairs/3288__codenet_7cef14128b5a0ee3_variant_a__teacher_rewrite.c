/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3288
 * Dataset record id: teacher::codenet_7cef14128b5a0ee3_variant_a::grounded_direct_v1
 * sample_id: codenet_7cef14128b5a0ee3_variant_a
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
int solve_augmented_system(double *aug, int n, double *x) {
    int stride = n + 1;

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = aug[col * stride + col];
        if (max_abs < 0.0) max_abs = -max_abs;

        for (int row = col + 1; row < n; ++row) {
            double v = aug[row * stride + col];
            if (v < 0.0) v = -v;
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs < 1e-12) return -1;

        if (pivot != col) {
            for (int j = col; j <= n; ++j) {
                double tmp = aug[col * stride + j];
                aug[col * stride + j] = aug[pivot * stride + j];
                aug[pivot * stride + j] = tmp;
            }
        }

        double pivot_val = aug[col * stride + col];
        for (int row = col + 1; row < n; ++row) {
            double below = aug[row * stride + col];
            if (below != 0.0) {
                double factor = below / pivot_val;
                aug[row * stride + col] = 0.0;
                for (int j = col + 1; j <= n; ++j) {
                    aug[row * stride + j] -= factor * aug[col * stride + j];
                }
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double rhs = aug[i * stride + n];
        for (int j = i + 1; j < n; ++j) {
            rhs -= aug[i * stride + j] * x[j];
        }

        double diag = aug[i * stride + i];
        if (diag > -1e-12 && diag < 1e-12) return -1;
        x[i] = rhs / diag;
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_augmented_system(double *aug, int n, double *x)
{
    int stride = n + 1;

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = aug[col * stride + col];
        if (max_abs < 0.0) max_abs = -max_abs;

        for (int row = col + 1; row < n; ++row) {
            double v = aug[row * stride + col];
            if (v < 0.0) v = -v;
            if (v > max_abs) {
                max_abs = v;
                pivot = row;
            }
        }

        if (max_abs < 1e-12) return -1;

        if (pivot != col) {
            double *row_col = aug + col * stride + col;
            double *row_pivot = aug + pivot * stride + col;
            int rem = n - col + 1;
            int off = 0;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)rem);
                vfloat64m1_t va = __riscv_vle64_v_f64m1(row_col + off, vl);
                vfloat64m1_t vb = __riscv_vle64_v_f64m1(row_pivot + off, vl);
                __riscv_vse64_v_f64m1(row_col + off, vb, vl);
                __riscv_vse64_v_f64m1(row_pivot + off, va, vl);
                off += (int)vl;
                rem -= (int)vl;
            }
        }

        double pivot_val = aug[col * stride + col];
        double *pivot_row = aug + col * stride;
        double *pivot_tail_base = pivot_row + (col + 1);

        for (int row = col + 1; row < n; ++row) {
            double *row_ptr = aug + row * stride;
            double below = row_ptr[col];
            if (below != 0.0) {
                double factor = below / pivot_val;
                row_ptr[col] = 0.0;

                double *row_tail = row_ptr + (col + 1);
                const double *pivot_tail = pivot_tail_base;
                int rem = n - col;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)rem);
                    vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_tail, vl);
                    vfloat64m1_t vp = __riscv_vle64_v_f64m1(pivot_tail, vl);
                    vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vp, factor, vl);
                    vr = __riscv_vfsub_vv_f64m1(vr, vprod, vl);
                    __riscv_vse64_v_f64m1(row_tail, vr, vl);
                    row_tail += (int)vl;
                    pivot_tail += (int)vl;
                    rem -= (int)vl;
                }
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        double rhs = aug[i * stride + n];
        for (int j = i + 1; j < n; ++j) {
            rhs -= aug[i * stride + j] * x[j];
        }

        double diag = aug[i * stride + i];
        if (diag > -1e-12 && diag < 1e-12) return -1;
        x[i] = rhs / diag;
    }

    return 0;
}
