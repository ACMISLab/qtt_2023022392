/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5205
 * Dataset record id: teacher::codenet_ce2d37055de0bb93_simple_seed::grounded_direct_v1
 * sample_id: codenet_ce2d37055de0bb93_simple_seed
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
double rvv_seed_mean_sq_dev_f64(const double *restrict s, int n)
{
    if (n <= 0) return 0.0;

    double mean = 0.0;
    for (int i = 0; i < n; ++i) {
        mean += s[i];
    }
    mean /= (double)n;

    double res = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = s[i] - mean;
        res += diff * diff;
    }
    res /= (double)n;

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_mean_sq_dev_f64(const double *restrict s, int n)
{
    if (n <= 0) return 0.0;

    int i = 0;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    size_t vl = vlmax;

    vfloat64m1_t vsum = __riscv_vle64_v_f64m1(s, vl);
    i += (int)vl;

    while (i < n) {
        vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vredsum = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vredsum, 1);

    double mean = sum / (double)n;

    i = 0;
    vl = vlmax;

    vfloat64m1_t vx0 = __riscv_vle64_v_f64m1(s, vl);
    vfloat64m1_t vdiff0 = __riscv_vfsub_vf_f64m1(vx0, mean, vl);
    vfloat64m1_t vacc = __riscv_vfmul_vv_f64m1(vdiff0, vdiff0, vl);
    i += (int)vl;

    while (i < n) {
        vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vf_f64m1(vx, mean, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
        i += (int)vl;
    }

    vfloat64m1_t vredsq = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double sumsq = 0.0;
    __riscv_vse64_v_f64m1(&sumsq, vredsq, 1);

    return sumsq / (double)n;
}
