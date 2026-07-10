/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2729
 * Dataset record id: teacher::codenet_64e3bc5a1bee485b_variant_a::grounded_direct_v1
 * sample_id: codenet_64e3bc5a1bee485b_variant_a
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
double jacobi_stride_relax(const double *a, const double *b, double *x, int n, int stride, double omega) {
    if (n <= 0) return 0.0;
    if (stride < 1) stride = 1;
    if (omega < 0.0) omega = 0.0;
    if (omega > 1.0) omega = 1.0;

    double total_abs_delta = 0.0;

    for (int i = 0; i < n; i += stride) {
        int base = i * n;
        double diag = a[base + i];
        double sum = 0.0;

        for (int j = 0; j < n; ++j) {
            if (j != i) {
                sum += a[base + j] * x[j];
            }
        }

        if (diag != 0.0) {
            double target = (b[i] - sum) / diag;
            double delta = target - x[i];

            if (delta > 0.0) {
                x[i] += omega * delta;
            } else {
                x[i] += 0.5 * omega * delta;
            }

            total_abs_delta += (delta >= 0.0) ? delta : -delta;
        }
    }

    return total_abs_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double jacobi_stride_relax(const double *a, const double *b, double *x, int n, int stride, double omega)
{
    if (n <= 0) return 0.0;
    if (stride < 1) stride = 1;
    if (omega < 0.0) omega = 0.0;
    if (omega > 1.0) omega = 1.0;

    const double omega_half = 0.5 * omega;
    const size_t n_u = (size_t)n;
    double total_abs_delta = 0.0;

    for (int i = 0; i < n; i += stride) {
        int base = i * n;
        const double *row = a + base;
        double diag = row[i];
        if (diag == 0.0) {
            continue;
        }

        const double xi = x[i];

        size_t vl = __riscv_vsetvl_e64m1(n_u);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

        size_t j = 0;
        for (; j + vl <= n_u; j += vl) {
            vfloat64m1_t va = __riscv_vle64_v_f64m1(row + j, vl);
            vfloat64m1_t vxv = __riscv_vle64_v_f64m1(x + j, vl);
            vfloat64m1_t vp = __riscv_vfmul_vv_f64m1(va, vxv, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vp, vl);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        double sum_all = __riscv_vfmv_f_s_f64m1_f64(vred);

        for (; j < n_u; ++j) {
            sum_all += row[j] * x[j];
        }

        double sum = sum_all - diag * xi;
        double target = (b[i] - sum) / diag;
        double delta = target - xi;

        if (delta > 0.0) {
            x[i] = xi + omega * delta;
        } else {
            x[i] = xi + omega_half * delta;
        }

        total_abs_delta += (delta >= 0.0) ? delta : -delta;
    }

    return total_abs_delta;
}
