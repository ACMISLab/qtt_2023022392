/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2304
 * Dataset record id: teacher::codenet_53b33377c6790639_simple_seed::grounded_direct_v1
 * sample_id: codenet_53b33377c6790639_simple_seed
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
double call(const float *restrict x, const float *restrict y, int n, int i) {
    double pow(double, double);
    double fabs(double);

    double D = 0.0;
    for (int k = 0; k < n; k++) {
        double diff = (double)x[k] - (double)y[k];
        D += pow(fabs(diff), (double)i);
    }
    return pow(D, 1.0 / (double)i);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double call(const float *restrict x, const float *restrict y, int n, int i)
{
    double pow(double, double);
    double fabs(double);

    if (i != 1 && i != 2 && i != 3 && i != 4) {
        double D = 0.0;
        for (int k = 0; k < n; k++) {
            double diff = (double)x[k] - (double)y[k];
            D += pow(fabs(diff), (double)i);
        }
        return pow(D, 1.0 / (double)i);
    }

    double D = 0.0;
    if (n > 0) {
        size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
        vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

        int k = 0;
        while (k < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + k, vl);
            vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + k, vl);

            __riscv_vsetvl_e64m2(vl);
            vfloat64m2_t vx64 = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
            vfloat64m2_t vy64 = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
            vfloat64m2_t vabs = __riscv_vfabs_v_f64m2(__riscv_vfsub_vv_f64m2(vx64, vy64, vl), vl);

            vfloat64m2_t vp;
            if (i == 1) {
                vp = vabs;
            } else if (i == 2) {
                vp = __riscv_vfmul_vv_f64m2(vabs, vabs, vl);
            } else if (i == 3) {
                vfloat64m2_t t = __riscv_vfmul_vv_f64m2(vabs, vabs, vl);
                vp = __riscv_vfmul_vv_f64m2(t, vabs, vl);
            } else {
                vfloat64m2_t t = __riscv_vfmul_vv_f64m2(vabs, vabs, vl);
                vp = __riscv_vfmul_vv_f64m2(t, t, vl);
            }

            vsum = __riscv_vfadd_vv_f64m2(vsum, vp, vl);
            k += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vzero, vlmax);
        D = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    return pow(D, 1.0 / (double)i);
}
