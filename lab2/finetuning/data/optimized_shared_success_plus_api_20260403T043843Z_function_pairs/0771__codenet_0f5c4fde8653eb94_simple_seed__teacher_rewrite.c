/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0771
 * Dataset record id: teacher::codenet_0f5c4fde8653eb94_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f5c4fde8653eb94_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
double minkowskiDist(int n, int p, const double *restrict x, const double *restrict y) {
    double fabs(double);
    double pow(double, double);

    double sum = 0.0;
    const double dp = (double)p;
    const double invp = 1.0 / dp;

    for (int i = 0; i < n; ++i) {
        const double d = fabs(x[i] - y[i]);
        sum += pow(d, dp);
    }
    return pow(sum, invp);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkowskiDist(int n, int p, const double *restrict x, const double *restrict y)
{
    double fabs(double);
    double pow(double, double);

    double sum = 0.0;
    const double dp = (double)p;
    const double invp = 1.0 / dp;

    if (p == 1) {
        if (n > 0) {
            const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

            const size_t nsz = (size_t)n;
            size_t i = 0;
            for (; i + vlmax <= nsz; i += vlmax) {
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
                vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);
                vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
                vd = __riscv_vfabs_v_f64m1(vd, vlmax);
                vacc = __riscv_vfadd_vv_f64m1(vacc, vd, vlmax);
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred =
                __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
            double sum_vec = 0.0;
            size_t vl1 = __riscv_vsetvl_e64m1(1);
            __riscv_vse64_v_f64m1(&sum_vec, vred, vl1);
            sum = sum_vec;

            for (; i < nsz; ++i) {
                sum += fabs(x[i] - y[i]);
            }
        }
    } else if (p == 2) {
        if (n > 0) {
            const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
            vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

            const size_t nsz = (size_t)n;
            size_t i = 0;
            for (; i + vlmax <= nsz; i += vlmax) {
                vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
                vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);
                vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
                vfloat64m1_t vd2 = __riscv_vfmul_vv_f64m1(vd, vd, vlmax);
                vacc = __riscv_vfadd_vv_f64m1(vacc, vd2, vlmax);
            }

            vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
            vfloat64m1_t vred =
                __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
            double sum_vec = 0.0;
            size_t vl1 = __riscv_vsetvl_e64m1(1);
            __riscv_vse64_v_f64m1(&sum_vec, vred, vl1);
            sum = sum_vec;

            for (; i < nsz; ++i) {
                double d = x[i] - y[i];
                sum += d * d;
            }
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const double d = fabs(x[i] - y[i]);
            sum += pow(d, dp);
        }
    }

    return pow(sum, invp);
}
