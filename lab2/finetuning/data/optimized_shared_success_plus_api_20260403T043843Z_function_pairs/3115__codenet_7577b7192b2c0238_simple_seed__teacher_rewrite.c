/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3115
 * Dataset record id: teacher::codenet_7577b7192b2c0238_simple_seed::grounded_direct_v1
 * sample_id: codenet_7577b7192b2c0238_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict pts, int n)
{
    extern double sqrt(double);

    if (n <= 0) return 0.0;

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += pts[i];
    }

    const double ave = sum / (double)n;

    sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = pts[i] - ave;
        sum += d * d;
    }

    return sqrt(sum / (double)n);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict pts, int n)
{
double sqrt(double);

    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(pts + i, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vx, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    const double sum = __riscv_vfmv_f_s_f64m1_f64(vsum);

    const double ave = sum / (double)n;

    vfloat64m1_t vacc2 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(pts + i, vl);
        vfloat64m1_t vd = __riscv_vfadd_vf_f64m1(vx, -ave, vl);
        vacc2 = __riscv_vfmacc_vv_f64m1(vacc2, vd, vd, vl);
        i += (int)vl;
    }

    vfloat64m1_t vsumsq = __riscv_vfredosum_vs_f64m1_f64m1(vacc2, vzero, vlmax);
    const double sumsq = __riscv_vfmv_f_s_f64m1_f64(vsumsq);

    return sqrt(sumsq / (double)n);
}
