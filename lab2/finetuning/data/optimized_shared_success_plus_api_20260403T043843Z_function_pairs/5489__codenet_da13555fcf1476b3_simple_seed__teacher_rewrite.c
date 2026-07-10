/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5489
 * Dataset record id: teacher::codenet_da13555fcf1476b3_simple_seed::grounded_direct_v1
 * sample_id: codenet_da13555fcf1476b3_simple_seed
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
double lp_p_norm_distance(const double *restrict x, const double *restrict y, int n, double p)
{
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        d = (d < 0.0) ? -d : d;
        acc += pow(d, p);
    }
    return pow(acc, 1.0 / p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double lp_p_norm_distance(const double *restrict x, const double *restrict y, int n, double p)
{
    double acc = 0.0;
    if (n <= 0) {
        return pow(acc, 1.0 / p);
    }

    if (p == 1.0 || p == 2.0 || p == 3.0 || p == 4.0) {
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
            vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(__riscv_vfsub_vv_f64m1(vx, vy, vl), vl);

            vfloat64m1_t vpow;
            if (p == 1.0) {
                vpow = vabs;
            } else {
                vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
                if (p == 2.0) {
                    vpow = vsq;
                } else if (p == 3.0) {
                    vpow = __riscv_vfmul_vv_f64m1(vsq, vabs, vl);
                } else {
                    vpow = __riscv_vfmul_vv_f64m1(vsq, vsq, vl);
                }
            }

            vacc = __riscv_vfadd_vv_f64m1(vacc, vpow, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        double out[1];
        size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
        __riscv_vse64_v_f64m1(out, vred, vl1);
        acc = out[0];
    } else {
        for (int i = 0; i < n; ++i) {
            double d = x[i] - y[i];
            d = (d < 0.0) ? -d : d;
            acc += pow(d, p);
        }
    }

    return pow(acc, 1.0 / p);
}
