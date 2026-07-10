/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6253
 * Dataset record id: teacher::codenet_cbc5df1337eb2a85_simple_seed::whitelist_strict_v1
 * sample_id: codenet_cbc5df1337eb2a85_simple_seed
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
double lp_norm_p(const double *restrict z, int n, double p) {
    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        d += pow(z[i], p);
    }
    return pow(d, 1.0 / p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double lp_norm_p(const double *restrict z, int n, double p) {
    double pow(double, double);
    double sqrt(double);

    double d = 0.0;

    if (n > 0 && p == 2.0) {
        const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int i = 0;
        const int limit = n - (int)(n % (int)vlmax);
        for (; i < limit; i += (int)vlmax) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(&z[i], vlmax);
            vfloat64m1_t vxx = __riscv_vfmul_vv_f64m1(vx, vx, vlmax);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vxx, vlmax);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        d = __riscv_vfmv_f_s_f64m1_f64(vred);

        for (; i < n; ++i) {
            const double x = z[i];
            d += x * x;
        }

        return sqrt(d);
    }

    if (n > 0 && p == 1.0) {
        const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        int i = 0;
        const int limit = n - (int)(n % (int)vlmax);
        for (; i < limit; i += (int)vlmax) {
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(&z[i], vlmax);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vlmax);
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        d = __riscv_vfmv_f_s_f64m1_f64(vred);

        for (; i < n; ++i) {
            d += z[i];
        }

        return d;
    }

    for (int i = 0; i < n; ++i) {
        d += pow(z[i], p);
    }
    return pow(d, 1.0 / p);
}
