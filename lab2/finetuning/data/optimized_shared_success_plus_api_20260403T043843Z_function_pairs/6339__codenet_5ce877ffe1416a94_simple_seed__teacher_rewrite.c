/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6339
 * Dataset record id: teacher::codenet_5ce877ffe1416a94_simple_seed::skeleton_first_v1
 * sample_id: codenet_5ce877ffe1416a94_simple_seed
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
double max_abs_diff_f64(const double *restrict vx, const double *restrict vy, int n)
{
    double dist_max = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = vx[i] - vy[i];
        double tmp = (d < 0.0) ? -d : d;
        dist_max = (tmp > dist_max) ? tmp : dist_max;
    }
    return dist_max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_abs_diff_f64(const double *restrict vx, const double *restrict vy, int n)
{
    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vmax_v = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        vfloat64m1_t x = __riscv_vle64_v_f64m1(vx + i, vlmax);
        vfloat64m1_t y = __riscv_vle64_v_f64m1(vy + i, vlmax);
        vfloat64m1_t d = __riscv_vfsub_vv_f64m1(x, y, vlmax);
        vfloat64m1_t ad = __riscv_vfabs_v_f64m1(d, vlmax);
        vmax_v = __riscv_vfmax_vv_f64m1(vmax_v, ad, vlmax);
    }

    double tail_max = 0.0;
    for (; i < n; ++i) {
        double d = vx[i] - vy[i];
        if (d < 0.0) d = -d;
        if (d > tail_max) tail_max = d;
    }

    double init0 = 0.0;
    vfloat64m1_t init_v = __riscv_vle64_v_f64m1(&init0, (size_t)1);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax_v, init_v, vlmax);
    double vec_max = 0.0;
    __riscv_vse64_v_f64m1(&vec_max, vred, (size_t)1);
    return (vec_max > tail_max) ? vec_max : tail_max;
}
