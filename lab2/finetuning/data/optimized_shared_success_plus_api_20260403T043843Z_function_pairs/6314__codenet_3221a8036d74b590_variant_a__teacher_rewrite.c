/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6314
 * Dataset record id: teacher::codenet_3221a8036d74b590_variant_a::skeleton_first_v1
 * sample_id: codenet_3221a8036d74b590_variant_a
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
int solve_tridiagonal_strided(
    int n,
    int stride,
    const double *lower,
    const double *diag,
    const double *upper,
    const double *rhs,
    double eps,
    double *x,
    double *tmp)
{
    if (n <= 0 || stride <= 0 || !lower || !diag || !upper || !rhs || !x || !tmp) {
        return 0;
    }

    double d0 = diag[0];
    if (d0 < 0.0) {
        d0 = -d0;
    }
    if (d0 <= eps) {
        return 0;
    }

    tmp[0] = (n > 1) ? (upper[0] / diag[0]) : 0.0;
    x[0] = rhs[0] / diag[0];

    for (int i = 1; i < n; ++i) {
        double denom = diag[i] - lower[i] * tmp[i - 1];
        double adenom = denom < 0.0 ? -denom : denom;
        if (adenom <= eps) {
            return 0;
        }

        tmp[i] = (i + 1 < n) ? (upper[i] / denom) : 0.0;

        double v = (rhs[i * stride] - lower[i] * x[(i - 1) * stride]) / denom;
        if (v > 1e12) {
            v = 1e12;
        } else if (v < -1e12) {
            v = -1e12;
        }
        x[i * stride] = v;
    }

    for (int i = n - 2; i >= 0; --i) {
        x[i * stride] -= tmp[i] * x[(i + 1) * stride];
    }

    double residual_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        double ax = diag[i] * x[i * stride];
        if (i > 0) {
            ax += lower[i] * x[(i - 1) * stride];
        }
        if (i + 1 < n) {
            ax += upper[i] * x[(i + 1) * stride];
        }

        double r = rhs[i * stride] - ax;
        residual_sq += r * r;
    }

    return residual_sq == residual_sq;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve_tridiagonal_strided(
    int n,
    int stride,
    const double *lower,
    const double *diag,
    const double *upper,
    const double *rhs,
    double eps,
    double *x,
    double *tmp)
{
    if (n <= 0 || stride <= 0 || !lower || !diag || !upper || !rhs || !x || !tmp) {
        return 0;
    }

    double d0 = diag[0];
    if (d0 < 0.0) {
        d0 = -d0;
    }
    if (d0 <= eps) {
        return 0;
    }

    tmp[0] = (n > 1) ? (upper[0] / diag[0]) : 0.0;
    x[0] = rhs[0] / diag[0];

    for (int i = 1; i < n; ++i) {
        double denom = diag[i] - lower[i] * tmp[i - 1];
        double adenom = denom < 0.0 ? -denom : denom;
        if (adenom <= eps) {
            return 0;
        }

        tmp[i] = (i + 1 < n) ? (upper[i] / denom) : 0.0;

        double v = (rhs[i * stride] - lower[i] * x[(i - 1) * stride]) / denom;
        if (v > 1e12) {
            v = 1e12;
        } else if (v < -1e12) {
            v = -1e12;
        }
        x[i * stride] = v;
    }

    for (int i = n - 2; i >= 0; --i) {
        x[i * stride] -= tmp[i] * x[(i + 1) * stride];
    }

    double residual_sq = 0.0;

    if (n == 1) {
        double ax0 = diag[0] * x[0];
        double r0 = rhs[0] - ax0;
        residual_sq = r0 * r0;
        return residual_sq == residual_sq;
    }

    {
        double ax0 = diag[0] * x[0] + upper[0] * x[stride];
        double r0 = rhs[0] - ax0;
        residual_sq += r0 * r0;
    }

    if (n > 2) {
        const int count = n - 2;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

        size_t vl = __riscv_vsetvl_e64m1((size_t)count);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

        int i = 1;
        int limit = 1 + (count / (int)vl) * (int)vl;
        for (; i < limit; i += (int)vl) {
            vfloat64m1_t vdiag = __riscv_vle64_v_f64m1(diag + i, vl);
            vfloat64m1_t vlower = __riscv_vle64_v_f64m1(lower + i, vl);
            vfloat64m1_t vupper = __riscv_vle64_v_f64m1(upper + i, vl);

            const double *x_cur = x + (ptrdiff_t)(i * stride);
            const double *x_prev = x + (ptrdiff_t)((i - 1) * stride);
            const double *x_next = x + (ptrdiff_t)((i + 1) * stride);
            const double *rhs_cur = rhs + (ptrdiff_t)(i * stride);

            vfloat64m1_t vx0 = __riscv_vlse64_v_f64m1(x_cur, byte_stride, vl);
            vfloat64m1_t vxp = __riscv_vlse64_v_f64m1(x_prev, byte_stride, vl);
            vfloat64m1_t vxn = __riscv_vlse64_v_f64m1(x_next, byte_stride, vl);
            vfloat64m1_t vrhs = __riscv_vlse64_v_f64m1(rhs_cur, byte_stride, vl);

            vfloat64m1_t vax = __riscv_vfmul_vv_f64m1(vdiag, vx0, vl);
            vax = __riscv_vfadd_vv_f64m1(vax, __riscv_vfmul_vv_f64m1(vlower, vxp, vl), vl);
            vax = __riscv_vfadd_vv_f64m1(vax, __riscv_vfmul_vv_f64m1(vupper, vxn, vl), vl);

            vfloat64m1_t vr = __riscv_vfsub_vv_f64m1(vrhs, vax, vl);
            vfloat64m1_t vrsq = __riscv_vfmul_vv_f64m1(vr, vr, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vrsq, vl);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        residual_sq += __riscv_vfmv_f_s_f64m1_f64(vres);

        for (; i < n - 1; ++i) {
            double ax = diag[i] * x[i * stride] + lower[i] * x[(i - 1) * stride] + upper[i] * x[(i + 1) * stride];
            double r = rhs[i * stride] - ax;
            residual_sq += r * r;
        }
    }

    {
        int i = n - 1;
        double ax = diag[i] * x[i * stride] + lower[i] * x[(i - 1) * stride];
        double r = rhs[i * stride] - ax;
        residual_sq += r * r;
    }

    return residual_sq == residual_sq;
}
