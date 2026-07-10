/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1165
 * Dataset record id: teacher::codenet_29826126b732b2ec_simple_seed::grounded_direct_v1
 * sample_id: codenet_29826126b732b2ec_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += 1.0 / (double)a[i];
    }
    double inv_sum = 1.0 / sum;
    return inv_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const float *restrict a, int n)
{
    double sum = 0.0;
    if (n <= 0) {
        return 1.0 / sum;
    }

    const size_t nn = (size_t)n;
    size_t i = 0;

    const size_t vlmax = __riscv_vsetvl_e32mf2(nn);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    const vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vlmax);

    while (i < nn) {
        size_t vl = __riscv_vsetvl_e32mf2(nn - i);
        vfloat32mf2_t va = __riscv_vle32_v_f32mf2(a + i, vl);
        vfloat64m1_t da = __riscv_vfwcvt_f_f_v_f64m1(va, vl);
        vfloat64m1_t vrec = __riscv_vfdiv_vv_f64m1(vone, da, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vrec, vl);
        i += vl;
    }

    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    const vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    return 1.0 / sum;
}
