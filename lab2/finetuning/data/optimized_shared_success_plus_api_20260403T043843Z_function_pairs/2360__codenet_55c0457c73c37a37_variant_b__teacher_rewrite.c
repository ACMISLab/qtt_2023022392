/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2360
 * Dataset record id: teacher::codenet_55c0457c73c37a37_variant_b::grounded_direct_v1
 * sample_id: codenet_55c0457c73c37a37_variant_b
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
int gauss_jordan_solve(int n, double *aug, int stride, double eps, double *x) {
    if (n <= 0 || stride < n + 1 || aug == 0 || x == 0) {
        return 0;
    }

    for (int col = 0; col < n; ++col) {
        int pivot_row = col;
        double max_abs = aug[col * stride + col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int r = col + 1; r < n; ++r) {
            double v = aug[r * stride + col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot_row = r;
            }
        }

        if (max_abs <= eps) {
            return 0;
        }

        if (pivot_row != col) {
            for (int c = col; c <= n; ++c) {
                double tmp = aug[col * stride + c];
                aug[col * stride + c] = aug[pivot_row * stride + c];
                aug[pivot_row * stride + c] = tmp;
            }
        }

        double pivot = aug[col * stride + col];
        for (int c = col; c <= n; ++c) {
            aug[col * stride + c] /= pivot;
        }

        for (int r = 0; r < n; ++r) {
            if (r == col) {
                continue;
            }
            double factor = aug[r * stride + col];
            if (factor == 0.0) {
                continue;
            }
            for (int c = col; c <= n; ++c) {
                aug[r * stride + c] -= factor * aug[col * stride + c];
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        x[i] = aug[i * stride + n];
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gauss_jordan_solve(int n, double *aug, int stride, double eps, double *x)
{
    if (n <= 0 || stride < n + 1 || aug == 0 || x == 0) {
        return 0;
    }

    for (int col = 0; col < n; ++col) {
        int pivot_row = col;
        double max_abs = aug[col * stride + col];
        if (max_abs < 0.0) {
            max_abs = -max_abs;
        }

        for (int r = col + 1; r < n; ++r) {
            double v = aug[r * stride + col];
            if (v < 0.0) {
                v = -v;
            }
            if (v > max_abs) {
                max_abs = v;
                pivot_row = r;
            }
        }

        if (max_abs <= eps) {
            return 0;
        }

        if (pivot_row != col) {
            double *row_col = aug + (ptrdiff_t)col * stride + col;
            double *row_piv = aug + (ptrdiff_t)pivot_row * stride + col;
            int len = n - col + 1;
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
                vfloat64m1_t a = __riscv_vle64_v_f64m1(row_col + off, vl);
                vfloat64m1_t b = __riscv_vle64_v_f64m1(row_piv + off, vl);
                __riscv_vse64_v_f64m1(row_col + off, b, vl);
                __riscv_vse64_v_f64m1(row_piv + off, a, vl);
                off += (int)vl;
            }
        }

        {
            double *row_col = aug + (ptrdiff_t)col * stride + col;
            int len = n - col + 1;
            double inv_pivot = 1.0 / row_col[0];
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
                vfloat64m1_t v = __riscv_vle64_v_f64m1(row_col + off, vl);
                v = __riscv_vfmul_vf_f64m1(v, inv_pivot, vl);
                __riscv_vse64_v_f64m1(row_col + off, v, vl);
                off += (int)vl;
            }
        }

        for (int r = 0; r < n; ++r) {
            if (r == col) {
                continue;
            }

            double *row_r = aug + (ptrdiff_t)r * stride + col;
            double *row_col = aug + (ptrdiff_t)col * stride + col;
            double factor = row_r[0];
            if (factor == 0.0) {
                continue;
            }

            int len = n - col + 1;
            int off = 0;
            while (off < len) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(len - off));
                vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_r + off, vl);
                vfloat64m1_t vc = __riscv_vle64_v_f64m1(row_col + off, vl);
                vr = __riscv_vfmacc_vf_f64m1(vr, -factor, vc, vl);
                __riscv_vse64_v_f64m1(row_r + off, vr, vl);
                off += (int)vl;
            }
        }
    }

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vxv = __riscv_vlse64_v_f64m1(aug + (ptrdiff_t)i * stride + n, byte_stride, vl);
            __riscv_vse64_v_f64m1(x + i, vxv, vl);
            i += (int)vl;
        }
    }

    return 1;
}
