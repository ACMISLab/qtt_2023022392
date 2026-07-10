/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5311
 * Dataset record id: teacher::codenet_d31e6e41375a61be_simple_seed::grounded_direct_v1
 * sample_id: codenet_d31e6e41375a61be_simple_seed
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
double lp_distance_f64(const double *restrict x, const double *restrict y, int n, double p)
{
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double temp = __builtin_fabs(x[i] - y[i]);
        sum += __builtin_pow(temp, p);
    }
    return __builtin_pow(sum, 1.0 / p);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double lp_distance_f64(const double *restrict x, const double *restrict y, int n, double p)
{
    if (n <= 0) {
        return __builtin_pow(0.0, 1.0 / p);
    }

    if (p == 1.0) {
        const size_t un = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e64m1(un);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (size_t i = 0; i < un; ) {
            size_t vl = __riscv_vsetvl_e64m1(un - i);
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
            vfloat64m1_t vabsd = __riscv_vfabs_v_f64m1(__riscv_vfsub_vv_f64m1(vx, vy, vl), vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, vabsd, vl);
            i += vl;
        }

        vlmax = __riscv_vsetvl_e64m1(un);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        return __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    if (p == 2.0) {
        const size_t un = (size_t)n;
        size_t vlmax = __riscv_vsetvl_e64m1(un);
        vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (size_t i = 0; i < un; ) {
            size_t vl = __riscv_vsetvl_e64m1(un - i);
            vfloat64m1_t vdiff =
                __riscv_vfsub_vv_f64m1(__riscv_vle64_v_f64m1(x + i, vl), __riscv_vle64_v_f64m1(y + i, vl), vl);
            vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl), vl);
            i += vl;
        }

        vlmax = __riscv_vsetvl_e64m1(un);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
        double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
        return __builtin_pow(sum, 0.5);
    }

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double temp = __builtin_fabs(x[i] - y[i]);
        sum += __builtin_pow(temp, p);
    }
    return __builtin_pow(sum, 1.0 / p);
}
