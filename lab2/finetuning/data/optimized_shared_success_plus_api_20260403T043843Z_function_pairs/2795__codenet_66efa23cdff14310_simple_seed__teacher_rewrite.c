/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2795
 * Dataset record id: teacher::codenet_66efa23cdff14310_simple_seed::grounded_direct_v1
 * sample_id: codenet_66efa23cdff14310_simple_seed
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
double chebyshev(int n, const double *restrict x, const double *restrict y) {
    double ret = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        d = (d < 0.0) ? -d : d;
        ret = (d > ret) ? d : ret;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double chebyshev(int n, const double *restrict x, const double *restrict y)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vzero, vlmax);
    double ret;
    __riscv_vse64_v_f64m1(&ret, vred, (size_t)1);
    return ret;
}
