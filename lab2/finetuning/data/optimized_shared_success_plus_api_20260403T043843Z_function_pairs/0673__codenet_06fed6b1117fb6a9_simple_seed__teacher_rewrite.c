/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0673
 * Dataset record id: teacher::codenet_06fed6b1117fb6a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_06fed6b1117fb6a9_simple_seed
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
double simple_seed_stddev_f64(const double *restrict s, int n) {
    double S = 0.0;
    double D = 0.0;
    for (int i = 0; i < n; i++) S += s[i];
    double m = S / (double)n;
    for (int i = 0; i < n; i++) D += (s[i] - m) * (s[i] - m);
    double d = __builtin_sqrt(D / (double)n);
    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_stddev_f64(const double *restrict s, int n)
{
    double S = 0.0;
    double D = 0.0;

    size_t vlmax = 0;
    if (n > 0) {
        vlmax = __riscv_vsetvl_e64m1((size_t)n);

        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
            vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        S = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    double m = S / (double)n;

    if (n > 0) {
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        for (int i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
            vfloat64m1_t vdiff = __riscv_vfsub_vf_f64m1(vx, m, vl);
            vacc = __riscv_vfmacc_vv_f64m1(vacc, vdiff, vdiff, vl);
            i += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        D = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    double d = __builtin_sqrt(D / (double)n);
    return d;
}
