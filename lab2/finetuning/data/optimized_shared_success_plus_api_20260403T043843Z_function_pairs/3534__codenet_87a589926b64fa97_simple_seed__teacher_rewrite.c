/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3534
 * Dataset record id: teacher::codenet_87a589926b64fa97_simple_seed::grounded_direct_v1
 * sample_id: codenet_87a589926b64fa97_simple_seed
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
double minkowski(const double *restrict x, const double *restrict y, int n, int p) {
    double D = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        double ad = d < 0.0 ? -d : d;
        D += pow(ad, (double)p);
    }
    D = pow(D, 1.0 / (double)p);
    return D;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkowski(const double *restrict x, const double *restrict y, int n, int p)
{
    if (n <= 0) {
        double D = 0.0;
        return pow(D, 1.0 / (double)p);
    }

    if (p == 1 || p == 2) {
        const size_t n_u = (size_t)n;
        const size_t vl = __riscv_vsetvl_e64m1(n_u);
        const size_t n_vec = n_u - (n_u % vl);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);
        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);

        for (size_t i = 0; i < n_vec; i += vl) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
            vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
            if (p == 1) {
                vfloat64m1_t vad = __riscv_vfabs_v_f64m1(vd, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, vad, vl);
            } else {
                vfloat64m1_t vq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
                vacc = __riscv_vfadd_vv_f64m1(vacc, vq, vl);
            }
        }

        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vl);
        double D = __riscv_vfmv_f_s_f64m1_f64(vred);

        if (p == 1) {
            for (size_t i = n_vec; i < n_u; ++i) {
                double d = x[i] - y[i];
                D += d < 0.0 ? -d : d;
            }
            return D;
        }

        for (size_t i = n_vec; i < n_u; ++i) {
            double d = x[i] - y[i];
            D += d * d;
        }
        return pow(D, 0.5);
    }

    double D = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        double ad = d < 0.0 ? -d : d;
        D += pow(ad, (double)p);
    }
    return pow(D, 1.0 / (double)p);
}
