/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3081
 * Dataset record id: teacher::codenet_73fb3c01c25e8f13_variant_a::grounded_direct_v1
 * sample_id: codenet_73fb3c01c25e8f13_variant_a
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
int gauss_jordan_solve_strided(int n, double *a, int stride, const double *b, double *x, double eps) {
    for (int i = 0; i < n; ++i) {
        x[i] = b[i];
    }

    for (int i = 0; i < n; ++i) {
        int pivot = i;
        double best = a[i * stride + i];
        if (best < 0.0) best = -best;

        for (int r = i + 1; r < n; ++r) {
            double v = a[r * stride + i];
            if (v < 0.0) v = -v;
            if (v > best) {
                best = v;
                pivot = r;
            }
        }

        if (best <= eps) {
            return -1;
        }

        if (pivot != i) {
            for (int c = 0; c < n; ++c) {
                double tmp = a[i * stride + c];
                a[i * stride + c] = a[pivot * stride + c];
                a[pivot * stride + c] = tmp;
            }
            double tx = x[i];
            x[i] = x[pivot];
            x[pivot] = tx;
        }

        double diag = a[i * stride + i];
        for (int c = 0; c < n; ++c) {
            a[i * stride + c] /= diag;
        }
        x[i] /= diag;

        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            double factor = a[r * stride + i];
            if (factor != 0.0) {
                a[r * stride + i] = 0.0;
                for (int c = i + 1; c < n; ++c) {
                    a[r * stride + c] -= factor * a[i * stride + c];
                }
                x[r] -= factor * x[i];
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gauss_jordan_solve_strided(int n, double *a, int stride, const double *b, double *x, double eps)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);
        __riscv_vse64_v_f64m1(x + i, vb, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; ++i) {
        int pivot = i;
        double best = a[i * stride + i];
        if (best < 0.0) best = -best;

        for (int r = i + 1; r < n; ++r) {
            double v = a[r * stride + i];
            if (v < 0.0) v = -v;
            if (v > best) {
                best = v;
                pivot = r;
            }
        }

        if (best <= eps) {
            return -1;
        }

        if (pivot != i) {
            double *row_i = a + i * stride;
            double *row_p = a + pivot * stride;
            for (int c = 0; c < n; ) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
                vfloat64m1_t vi = __riscv_vle64_v_f64m1(row_i + c, vl);
                vfloat64m1_t vp = __riscv_vle64_v_f64m1(row_p + c, vl);
                __riscv_vse64_v_f64m1(row_i + c, vp, vl);
                __riscv_vse64_v_f64m1(row_p + c, vi, vl);
                c += (int)vl;
            }
            double tx = x[i];
            x[i] = x[pivot];
            x[pivot] = tx;
        }

        double *row_i = a + i * stride;
        double diag = row_i[i];
        for (int c = 0; c < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
            vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_i + c, vl);
            vr = __riscv_vfdiv_vf_f64m1(vr, diag, vl);
            __riscv_vse64_v_f64m1(row_i + c, vr, vl);
            c += (int)vl;
        }
        x[i] /= diag;
        const double xi = x[i];

        for (int r = 0; r < n; ++r) {
            if (r == i) continue;
            double *row_r = a + r * stride;
            double factor = row_r[i];
            if (factor != 0.0) {
                row_r[i] = 0.0;
                int c = i + 1;
                while (c < n) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - c));
                    vfloat64m1_t vr = __riscv_vle64_v_f64m1(row_r + c, vl);
                    vfloat64m1_t vi = __riscv_vle64_v_f64m1(row_i + c, vl);
                    vfloat64m1_t vm = __riscv_vfmul_vf_f64m1(vi, factor, vl);
                    vr = __riscv_vfsub_vv_f64m1(vr, vm, vl);
                    __riscv_vse64_v_f64m1(row_r + c, vr, vl);
                    c += (int)vl;
                }
                x[r] -= factor * xi;
            }
        }
    }

    return 0;
}
