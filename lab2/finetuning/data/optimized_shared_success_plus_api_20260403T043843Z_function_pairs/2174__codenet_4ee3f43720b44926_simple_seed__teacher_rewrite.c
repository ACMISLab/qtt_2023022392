/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2174
 * Dataset record id: teacher::codenet_4ee3f43720b44926_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ee3f43720b44926_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict row, int n, double m) {
    double a = 0.0;
    if (n <= 0) return 0.0;

    for (int i = 0; i < n; ++i) {
        double d = row[i] - m;
        a += d * d;
    }

    return a / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict row, int n, double m)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t nn = (size_t)n;
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    while (i + vlmax <= nn) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(row + i, vlmax);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, m, vlmax);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vlmax);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vlmax);
        i += vlmax;
    }

    if (i < nn) {
        size_t vl = __riscv_vsetvl_e64m1(nn - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(row + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, m, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    double a = __riscv_vfmv_f_s_f64m1_f64(vred);
    return a / (double)n;
}
