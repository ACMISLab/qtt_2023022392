/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2151
 * Dataset record id: teacher::codenet_4e048fe1fc0c9ebc_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e048fe1fc0c9ebc_simple_seed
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
double rvv_seed_mean_fp(const double *restrict s, unsigned long n)
{
    double mean = 0.0;
    for (unsigned long i = 0; i < n; ++i)
    {
        mean += s[i];
    }
    mean *= (n ? (1.0 / (double)n) : 0.0);
    return mean;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_mean_fp(const double *restrict s, unsigned long n)
{
    if (n == 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    size_t n_sz = (size_t)n;
    for (; i + vlmax <= n_sz; i += vlmax) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vlmax);
    }

    if (i < n_sz) {
        size_t vl = n_sz - i;
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
        vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, vx, vl);
        (void)__riscv_vsetvl_e64m1(vlmax);
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vred);

    return sum * (1.0 / (double)n);
}
