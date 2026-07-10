/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6342
 * Dataset record id: teacher::codenet_662eb6f13b4c1f09_simple_seed::skeleton_first_v1
 * sample_id: codenet_662eb6f13b4c1f09_simple_seed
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
double rvv_seed_l1_distance_f64(const double *restrict x, const double *restrict y, int n)
{
    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        d += __builtin_fabs(x[i] - y[i]);
    }
    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_l1_distance_f64(const double *restrict x, const double *restrict y, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);

        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vabs, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
