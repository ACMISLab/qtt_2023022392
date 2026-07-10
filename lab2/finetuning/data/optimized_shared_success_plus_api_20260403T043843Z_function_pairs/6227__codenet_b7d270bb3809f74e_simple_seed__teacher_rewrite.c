/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6227
 * Dataset record id: teacher::codenet_b7d270bb3809f74e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b7d270bb3809f74e_simple_seed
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
double rvv_seed_stddev_f64(const double *restrict scores, int n_students)
{
    extern double sqrt(double);

    if (n_students <= 0) return 0.0;

    double sum = 0.0;
    for (int i = 0; i < n_students; ++i) sum += scores[i];

    double average = sum / (double)n_students;
    double var = 0.0;
    for (int i = 0; i < n_students; ++i) {
        double diff = average - scores[i];
        var += diff * diff;
    }

    return sqrt(var / (double)n_students);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_stddev_f64(const double *restrict scores, int n_students)
{
    double sqrt(double);

    if (n_students <= 0) return 0.0;

    const size_t nn = (size_t)n_students;
    const size_t vlmax = __riscv_vsetvl_e64m1(nn);
    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    vfloat64m1_t vsum = vzero;
    size_t i = 0;
    for (; i + vlmax <= nn; i += vlmax) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(scores + i, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vlmax);
    }
    if (i < nn) {
        const size_t vl = __riscv_vsetvl_e64m1(nn - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(scores + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vl);
    }

    vfloat64m1_t vsum_red = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vsum_red, 1);

    const double average = sum / (double)n_students;
    const vfloat64m1_t vavg = __riscv_vfmv_v_f_f64m1(average, vlmax);

    vfloat64m1_t vvar = vzero;
    i = 0;
    for (; i + vlmax <= nn; i += vlmax) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(scores + i, vlmax);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vavg, vx, vlmax);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vlmax);
        vvar = __riscv_vfadd_vv_f64m1(vvar, vsq, vlmax);
    }
    if (i < nn) {
        const size_t vl = __riscv_vsetvl_e64m1(nn - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(scores + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vavg, vx, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
        vvar = __riscv_vfadd_vv_f64m1(vvar, vsq, vl);
    }

    vfloat64m1_t vvar_red = __riscv_vfredusum_vs_f64m1_f64m1(vvar, vzero, vlmax);
    double var = 0.0;
    __riscv_vse64_v_f64m1(&var, vvar_red, 1);

    return sqrt(var / (double)n_students);
}
