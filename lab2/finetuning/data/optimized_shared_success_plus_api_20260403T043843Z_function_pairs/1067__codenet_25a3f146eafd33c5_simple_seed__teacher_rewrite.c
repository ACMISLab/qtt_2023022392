/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1067
 * Dataset record id: teacher::codenet_25a3f146eafd33c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_25a3f146eafd33c5_simple_seed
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
double rvv_seed_stddev_f64(const double *restrict s, int n)
{
    if (n <= 0) return 0.0;

    double m = 0.0;
    for (int i = 0; i < n; i++) {
        m += s[i];
    }

    double total = 0.0;
    double ave = m / (double)n;

    for (int i = 0; i < n; i++) {
        double tmp = (s[i] - ave) * (s[i] - ave);
        total += tmp;
    }

    extern double sqrt(double);
    double hensa = sqrt(total / (double)n);
    return hensa;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_stddev_f64(const double *restrict s, int n)
{
    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vrs = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double m = 0.0;
    __riscv_vse64_v_f64m1(&m, vrs, 1);

    double ave = m / (double)n;

    vfloat64m1_t vsumsq = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vf_f64m1(vx, ave, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
        vsumsq = __riscv_vfadd_vv_f64m1(vsumsq, vsq, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    vrs = __riscv_vfredusum_vs_f64m1_f64m1(vsumsq, vzero, vlmax);
    double total = 0.0;
    __riscv_vse64_v_f64m1(&total, vrs, 1);

    double sqrt(double);
    return sqrt(total / (double)n);
}
