/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5520
 * Dataset record id: teacher::codenet_db47327d13a952cb_simple_seed::grounded_direct_v1
 * sample_id: codenet_db47327d13a952cb_simple_seed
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
double rvv_seed_lp_norm_diff(const double *restrict X, const double *restrict Y, int n, double p)
{
    double pow(double, double);

    double total = 0.0;

    for (int i = 0; i < n; i++) {
        double d = X[i] - Y[i];
        d = (d < 0.0) ? -d : d;
        total += pow(d, p);
    }

    total = pow(total, 1.0 / p);
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_lp_norm_diff(const double *restrict X, const double *restrict Y, int n, double p)
{
    double pow(double, double);

    double total = 0.0;

    if (p == 2.0) {
        size_t n_u = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        size_t vec_n = n_u - (n_u % vlmax);

        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        for (size_t i = 0; i < vec_n; i += vlmax) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(X + i, vlmax);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(Y + i, vlmax);
            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
            vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vlmax);
            vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vabs, vabs, vlmax);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vsq, vlmax);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        __riscv_vse64_v_f64m1(&total, vred, 1);

        for (size_t i = vec_n; i < n_u; ++i) {
            double d = X[i] - Y[i];
            d = (d < 0.0) ? -d : d;
            total += d * d;
        }
    } else if (p == 1.0) {
        size_t n_u = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
        size_t vec_n = n_u - (n_u % vlmax);

        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        for (size_t i = 0; i < vec_n; i += vlmax) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(X + i, vlmax);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(Y + i, vlmax);
            vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
            vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vlmax);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vabs, vlmax);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        __riscv_vse64_v_f64m1(&total, vred, 1);

        for (size_t i = vec_n; i < n_u; ++i) {
            double d = X[i] - Y[i];
            d = (d < 0.0) ? -d : d;
            total += d;
        }
    } else {
        for (int i = 0; i < n; i++) {
            double d = X[i] - Y[i];
            d = (d < 0.0) ? -d : d;
            total += pow(d, p);
        }
    }

    total = pow(total, 1.0 / p);
    return total;
}
