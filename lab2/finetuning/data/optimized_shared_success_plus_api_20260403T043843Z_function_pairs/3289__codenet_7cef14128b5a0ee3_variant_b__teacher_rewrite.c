/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3289
 * Dataset record id: teacher::codenet_7cef14128b5a0ee3_variant_b::grounded_direct_v1
 * sample_id: codenet_7cef14128b5a0ee3_variant_b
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
int solve_augmented_system_scalar(int n, const double *a, const double *rhs, double *x, double *scratch) {
    if (n <= 0 || a == 0 || rhs == 0 || x == 0 || scratch == 0) {
        return -1;
    }

    int stride = n + 1;
    for (int i = 0; i < n; ++i) {
        int row_off = i * stride;
        int a_off = i * n;
        for (int j = 0; j < n; ++j) {
            scratch[row_off + j] = a[a_off + j];
        }
        scratch[row_off + n] = rhs[i];
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = scratch[col * stride + col];
        if (max_abs < 0.0) max_abs = -max_abs;

        for (int r = col + 1; r < n; ++r) {
            double v = scratch[r * stride + col];
            if (v < 0.0) v = -v;
            if (v > max_abs) {
                max_abs = v;
                pivot = r;
            }
        }

        if (max_abs < 1e-12) {
            return 0;
        }

        if (pivot != col) {
            int p_off = pivot * stride;
            int c_off = col * stride;
            for (int k = col; k <= n; ++k) {
                double tmp = scratch[c_off + k];
                scratch[c_off + k] = scratch[p_off + k];
                scratch[p_off + k] = tmp;
            }
        }

        double diag = scratch[col * stride + col];
        for (int r = col + 1; r < n; ++r) {
            int r_off = r * stride;
            int c_off = col * stride;
            double factor = scratch[r_off + col] / diag;
            scratch[r_off + col] = 0.0;
            for (int k = col + 1; k <= n; ++k) {
                scratch[r_off + k] -= factor * scratch[c_off + k];
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        int row_off = i * stride;
        double sum = scratch[row_off + n];
        for (int j = i + 1; j < n; ++j) {
            sum -= scratch[row_off + j] * x[j];
        }

        double diag = scratch[row_off + i];
        double abs_diag = diag < 0.0 ? -diag : diag;
        if (abs_diag < 1e-12) {
            return 0;
        }
        x[i] = sum / diag;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_augmented_system_scalar(int n, const double *a, const double *rhs, double *x, double *scratch)
{
    if (n <= 0 || a == 0 || rhs == 0 || x == 0 || scratch == 0) {
        return -1;
    }

    int stride = n + 1;
    for (int i = 0; i < n; ++i) {
        int row_off = i * stride;
        int a_off = i * n;
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(a + a_off + j, vl);
            __riscv_vse64_v_f64m1(scratch + row_off + j, v, vl);
            j += (int)vl;
        }

        scratch[row_off + n] = rhs[i];
    }

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = scratch[col * stride + col];
        if (max_abs < 0.0) max_abs = -max_abs;

        for (int r = col + 1; r < n; ++r) {
            double v = scratch[r * stride + col];
            if (v < 0.0) v = -v;
            if (v > max_abs) {
                max_abs = v;
                pivot = r;
            }
        }

        if (max_abs < 1e-12) {
            return 0;
        }

        if (pivot != col) {
            int p_off = pivot * stride;
            int c_off = col * stride;
            int len = (n - col + 1);
            double *c_row = scratch + c_off + col;
            double *p_row = scratch + p_off + col;

            int k = 0;
            while (k < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - k));
                vfloat64m1_t vc = __riscv_vle64_v_f64m1(c_row + k, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(p_row + k, vl);
                __riscv_vse64_v_f64m1(c_row + k, vp, vl);
                __riscv_vse64_v_f64m1(p_row + k, vc, vl);
                k += (int)vl;
            }
        }

        double diag = scratch[col * stride + col];
        for (int r = col + 1; r < n; ++r) {
            int r_off = r * stride;
            int c_off = col * stride;
            double factor = scratch[r_off + col] / diag;
            scratch[r_off + col] = 0.0;
            int len = n - col;
            double *r_row = scratch + r_off + (col + 1);
            const double *c_row = scratch + c_off + (col + 1);

            int k = 0;
            while (k < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - k));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(r_row + k, vl);
                vfloat64m1_t vc = __riscv_vle64_v_f64m1(c_row + k, vl);
                vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vc, factor, vl);
                vr = __riscv_vfsub_vv_f64m1(vr, vprod, vl);
                __riscv_vse64_v_f64m1(r_row + k, vr, vl);
                k += (int)vl;
            }
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        int row_off = i * stride;
        double sum = scratch[row_off + n];
        for (int j = i + 1; j < n; ++j) {
            sum -= scratch[row_off + j] * x[j];
        }

        double diag = scratch[row_off + i];
        double abs_diag = diag < 0.0 ? -diag : diag;
        if (abs_diag < 1e-12) {
            return 0;
        }
        x[i] = sum / diag;
    }

    return 1;
}
