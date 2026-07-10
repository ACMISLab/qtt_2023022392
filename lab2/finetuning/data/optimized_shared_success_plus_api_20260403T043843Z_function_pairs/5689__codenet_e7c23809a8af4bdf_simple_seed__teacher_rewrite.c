/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5689
 * Dataset record id: teacher::codenet_e7c23809a8af4bdf_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7c23809a8af4bdf_simple_seed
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
double euk(const float *restrict z, int n) {
    extern double sqrt(double);
    double ss = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = (double)z[i];
        ss += v * v;
    }
    return sqrt(ss);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double euk(const float *restrict z, int n)
{
    extern double sqrt(double);

    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    int i = 0;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vfloat32m1_t vz = __riscv_vle32_v_f32m1(z + i, vl);
        vfloat64m2_t vsq = __riscv_vfwmul_vv_f64m2(vz, vz, vl);
        vacc = __riscv_vfadd_vv_f64m2_tu(vacc, vacc, vsq, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    double ss = __riscv_vfmv_f_s_f64m1_f64(vred);
    return sqrt(ss);
}
