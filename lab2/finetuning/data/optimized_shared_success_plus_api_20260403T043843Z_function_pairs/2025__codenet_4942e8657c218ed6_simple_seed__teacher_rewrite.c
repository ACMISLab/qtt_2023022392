/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2025
 * Dataset record id: teacher::codenet_4942e8657c218ed6_simple_seed::grounded_direct_v1
 * sample_id: codenet_4942e8657c218ed6_simple_seed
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
double codenet_simple_seed_fp_v1(const float *restrict x, const float *restrict y, int n, double p)
{
    double d = 0.0;

    if (p > 0.0) {
        for (int i = 0; i < n; ++i) {
            double temp = (double)x[i] - (double)y[i];
            if (temp < 0.0) temp = -temp;
            d += pow(temp, p);
        }
        d = pow(d, 1.0 / p);
    } else {
        for (int i = 0; i < n; ++i) {
            double temp = (double)x[i] - (double)y[i];
            if (temp < 0.0) temp = -temp;
            if (temp > d) {
                d = temp;
            }
        }
    }

    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(const float *restrict x, const float *restrict y, int n, double p)
{
    double pow(double, double);

    double d = 0.0;

    if (p > 0.0) {
        for (int i = 0; i < n; ++i) {
            double temp = (double)x[i] - (double)y[i];
            if (temp < 0.0) {
                temp = -temp;
            }
            d += pow(temp, p);
        }
        d = pow(d, 1.0 / p);
        return d;
    }

    if (n <= 0) {
        return 0.0;
    }

    const size_t N = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e32m1(N);
    __riscv_vsetvl_e64m2(vlmax);
    vfloat64m2_t vmax = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    size_t i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1(N - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

        __riscv_vsetvl_e64m2(vl);
        vfloat64m2_t vx64 = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
        vfloat64m2_t vy64 = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
        vfloat64m2_t vabs = __riscv_vfabs_v_f64m2(__riscv_vfsub_vv_f64m2(vx64, vy64, vl), vl);
        vmax = __riscv_vfmax_vv_f64m2(vmax, vabs, vl);

        i += vl;
    }

    __riscv_vsetvl_e64m1(1);
    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);

    __riscv_vsetvl_e64m2(vlmax);
    vfloat64m1_t red = __riscv_vfredmax_vs_f64m2_f64m1(vmax, vzero1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
