/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2739
 * Dataset record id: teacher::codenet_652fd3a6eae6e5b2_simple_seed::grounded_direct_v1
 * sample_id: codenet_652fd3a6eae6e5b2_simple_seed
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
double simple_seed(double *restrict ma, double tmax) {
    int steps = (int)(tmax * 2.0);

    for (int i = 0; i <= steps; ++i) {
        double t = 0.5 * (double)i;
        ma[i] = t;
    }

    for (int i = steps; i >= 0; --i) {
        double t = 0.5 * (double)i;
        double v = ma[i];
        double alt = tmax - t;
        ma[i] = (v < alt) ? v : alt;
    }

    double s = 0.0;
    for (int i = 0; i <= steps; ++i) {
        s += ma[i];
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(double *restrict ma, double tmax)
{
    int steps = (int)(tmax * 2.0);
    if (steps < 0) {
        return 0.0;
    }

    for (int i = 0; i <= steps; ++i) {
        ma[i] = 0.5 * (double)i;
    }

    size_t n = (size_t)steps + 1;
    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - idx);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(ma + idx, vl);
        vfloat64m1_t alt = __riscv_vfrsub_vf_f64m1(v, tmax, vl);
        vfloat64m1_t out = __riscv_vfmin_vv_f64m1(v, alt, vl);
        __riscv_vse64_v_f64m1(ma + idx, out, vl);
        idx += vl;
    }

    double s = 0.0;
    size_t vlmax = __riscv_vsetvl_e64m1(n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - idx);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(ma + idx, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
        idx += vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    s = __riscv_vfmv_f_s_f64m1_f64(red);

    return s;
}
