/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5577
 * Dataset record id: teacher::codenet_df21e45716035416_simple_seed::grounded_direct_v1
 * sample_id: codenet_df21e45716035416_simple_seed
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
double lp_distance_p(const double *restrict x, const double *restrict y, int n, double p)
{
    extern double fabs(double);
    extern double pow(double, double);

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = x[i] - y[i];
        sum += pow(fabs(d), p);
    }
    return pow(sum, 1.0 / p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double lp_distance_p(const double *restrict x, const double *restrict y, int n, double p)
{
double fabs(double);
double pow(double, double);

    if (n <= 0) {
        return pow(0.0, 1.0 / p);
    }

    if (p == 1.0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);
            vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
            vfloat64m1_t va = __riscv_vfabs_v_f64m1(vd, vlmax);
            vsum = __riscv_vfadd_vv_f64m1(vsum, va, vlmax);
        }
        if (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
            vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
            vfloat64m1_t va = __riscv_vfabs_v_f64m1(vd, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, va, vl);
        }

        vfloat64m1_t vres =
            __riscv_vfredosum_vs_f64m1_f64m1(vsum, __riscv_vfmv_v_f_f64m1(0.0, vlmax), vlmax);
        double sum;
        __riscv_vse64_v_f64m1(&sum, vres, 1);
        return sum;
    }

    if (p == 2.0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int i = 0;
        for (; i + (int)vlmax <= n; i += (int)vlmax) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);
            vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
            vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vlmax);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vsq, vlmax);
        }
        if (i < n) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
            vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
            vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vsq, vl);
        }

        vfloat64m1_t vres =
            __riscv_vfredosum_vs_f64m1_f64m1(vsum, __riscv_vfmv_v_f_f64m1(0.0, vlmax), vlmax);
        double sum;
        __riscv_vse64_v_f64m1(&sum, vres, 1);
        return pow(sum, 0.5);
    }

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = x[i] - y[i];
        sum += pow(fabs(d), p);
    }

    return pow(sum, 1.0 / p);
}
