/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1556
 * Dataset record id: teacher::codenet_37a039e66bc6579e_simple_seed::grounded_direct_v1
 * sample_id: codenet_37a039e66bc6579e_simple_seed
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
double sum(int n, const double *restrict a) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += a[i];
    }
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sum(int n, const double *restrict a)
{
    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e64m1(nn - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(a + i, vl);
        vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vx, vl);
        i += vl;
    }

    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
