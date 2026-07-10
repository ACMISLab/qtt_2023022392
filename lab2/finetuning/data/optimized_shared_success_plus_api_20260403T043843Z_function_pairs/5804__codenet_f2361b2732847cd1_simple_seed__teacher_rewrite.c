/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5804
 * Dataset record id: teacher::codenet_f2361b2732847cd1_simple_seed::grounded_direct_v1
 * sample_id: codenet_f2361b2732847cd1_simple_seed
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
double simple_seed_fp(const double *restrict s, int count)
{
    double a = 0.0;
    double average = 0.0;

    for (int i = 0; i < count; ++i) {
        average += s[i];
    }
    average /= (double)count;

    for (int i = 0; i < count; ++i) {
        double d = s[i] - average;
        a += d * d;
    }

    a /= (double)count;
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp(const double *restrict s, int count)
{
    double a = 0.0;
    double average = 0.0;

    if (count <= 0) {
        average /= (double)count;
        a /= (double)count;
        return a;
    }

    size_t n = (size_t)count;
    size_t vlmax = __riscv_vsetvl_e64m1(n);

    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(s + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
        i += vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vsum_red = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vsum_red);
    average = sum / (double)count;

    vfloat64m1_t vsumsq = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(s + i, vl);
        vfloat64m1_t d = __riscv_vfsub_vf_f64m1(v, average, vl);
        vfloat64m1_t sq = __riscv_vfmul_vv_f64m1(d, d, vl);
        vsumsq = __riscv_vfadd_vv_f64m1(vsumsq, sq, vl);
        i += vl;
    }

    vfloat64m1_t vsumsq_red = __riscv_vfredusum_vs_f64m1_f64m1(vsumsq, vzero, vlmax);
    a = __riscv_vfmv_f_s_f64m1_f64(vsumsq_red);

    a /= (double)count;
    return a;
}
