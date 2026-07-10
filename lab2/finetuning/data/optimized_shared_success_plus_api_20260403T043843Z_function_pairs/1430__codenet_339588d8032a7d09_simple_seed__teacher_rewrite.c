/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1430
 * Dataset record id: teacher::codenet_339588d8032a7d09_simple_seed::grounded_direct_v1
 * sample_id: codenet_339588d8032a7d09_simple_seed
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
double lp_distance_fp(const double *restrict x, const double *restrict y, int n, int p) {
    extern double pow(double, double);
    extern double fabs(double);

    double d = 0.0;

    if (p != -1) {
        for (int i = 0; i < n; ++i) {
            double t = fabs(x[i] - y[i]);
            d += pow(t, (double)p);
        }
        d = pow(d, 1.0 / (double)p);
    } else {
        for (int i = 0; i < n; ++i) {
            double t = fabs(x[i] - y[i]);
            d = (t > d) ? t : d;
        }
    }

    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double lp_distance_fp(const double *restrict x, const double *restrict y, int n, int p)
{
    extern double pow(double, double);
    extern double fabs(double);

    if (n <= 0) {
        return 0.0;
    }

    if (p == -1) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
            vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
            vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vzero, vlmax);
        return __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    if (p == 1 || p == 2 || p == 3 || p == 4) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);

            if (p == 1) {
                vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, vabs, vl);
            } else if (p == 2) {
                vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, v2, vl);
            } else if (p == 3) {
                vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
                vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
                vfloat64m1_t v3 = __riscv_vfmul_vv_f64m1(v2, vabs, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, v3, vl);
            } else {
                vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
                vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
                vfloat64m1_t v4 = __riscv_vfmul_vv_f64m1(v2, v2, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, v4, vl);
            }

            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        double d = __riscv_vfmv_f_s_f64m1_f64(vred);
        return pow(d, 1.0 / (double)p);
    }

    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        double t = fabs(x[i] - y[i]);
        d += pow(t, (double)p);
    }
    d = pow(d, 1.0 / (double)p);
    return d;
}
