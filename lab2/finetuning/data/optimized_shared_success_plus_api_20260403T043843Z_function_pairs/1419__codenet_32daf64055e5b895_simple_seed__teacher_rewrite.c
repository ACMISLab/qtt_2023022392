/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1419
 * Dataset record id: teacher::codenet_32daf64055e5b895_simple_seed::grounded_direct_v1
 * sample_id: codenet_32daf64055e5b895_simple_seed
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
double rvv_seed_minkowski_fp(const float *restrict x, const float *restrict y, int n, int p)
{
    double pow(double, double);
    double fabs(double);

    double d = 0.0;
    if (p != 2147483647)
    {
        for (int i = 0; i < n; ++i)
        {
            double diff = (double)x[i] - (double)y[i];
            d += pow(fabs(diff), (double)p);
        }
        d = pow(d, 1.0 / (double)p);
    }
    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_minkowski_fp(const float *restrict x, const float *restrict y, int n, int p)
{
    double pow(double, double);
    double fabs(double);

    double d = 0.0;
    if (p == 2147483647) {
        return d;
    }

    if (p == 1) {
        if (n <= 0) {
            return 0.0;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

            vfloat64m2_t vxd = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
            vfloat64m2_t vyd = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
            vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(vxd, vyd, vl);
            vfloat64m2_t vabs = __riscv_vfabs_v_f64m2(vdiff, vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, vabs, vl);
            i += (int)vl;
        }

        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, (size_t)1);
        vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vinit, vlmax);
        __riscv_vse64_v_f64m1(&d, vres, (size_t)1);
        return d;
    }

    if (p == 2) {
        if (n <= 0) {
            return 0.0;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
            vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

            vfloat64m2_t vxd = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
            vfloat64m2_t vyd = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
            vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(vxd, vyd, vl);
            vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vdiff, vdiff, vl);
            vacc = __riscv_vfadd_vv_f64m2(vacc, vsq, vl);
            i += (int)vl;
        }

        vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, (size_t)1);
        vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vinit, vlmax);
        __riscv_vse64_v_f64m1(&d, vres, (size_t)1);
        return pow(d, 0.5);
    }

    for (int i = 0; i < n; ++i) {
        double diff = (double)x[i] - (double)y[i];
        d += pow(fabs(diff), (double)p);
    }
    d = pow(d, 1.0 / (double)p);
    return d;
}
