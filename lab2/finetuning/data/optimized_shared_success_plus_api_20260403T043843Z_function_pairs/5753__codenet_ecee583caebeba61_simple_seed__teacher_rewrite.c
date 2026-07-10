/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5753
 * Dataset record id: teacher::codenet_ecee583caebeba61_simple_seed::grounded_direct_v1
 * sample_id: codenet_ecee583caebeba61_simple_seed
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
double thr_fp(const float *restrict z, int n) {
    extern double pow(double, double);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = (double)z[i];
        sum += v * v * v;
    }
    return pow(sum, 1.0 / 3.0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double thr_fp(const float *restrict z, int n)
{
double pow(double, double);

    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vz_f32 = __riscv_vle32_v_f32m1(z + i, vl);
        vfloat64m2_t vz = __riscv_vfwcvt_f_f_v_f64m2(vz_f32, vl);
        vfloat64m2_t v2 = __riscv_vfmul_vv_f64m2(vz, vz, vl);
        vfloat64m2_t v3 = __riscv_vfmul_vv_f64m2(v2, vz, vl);
        vacc = __riscv_vfadd_vv_f64m2_tu(vacc, vacc, v3, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vred);

    return pow(sum, 1.0 / 3.0);
}
