/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1452
 * Dataset record id: teacher::codenet_349a7f0203330662_simple_seed::grounded_direct_v1
 * sample_id: codenet_349a7f0203330662_simple_seed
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
double minkowski_inf(int n, const double *restrict x, const double *restrict y) {
    double D = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = x[i] - y[i];
        diff = diff < 0.0 ? -diff : diff;
        D = diff > D ? diff : D;
    }
    return D;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkowski_inf(int n, const double *restrict x, const double *restrict y)
{
    if (n <= 0) return 0.0;

    size_t nn = (size_t)n;
    size_t vl = __riscv_vsetvl_e64m1(nn);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vl);

    size_t i = 0;
    for (; i + vl <= nn; i += vl) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vl);
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vl);
    double D = __riscv_vfmv_f_s_f64m1_f64(vred);

    for (; i < nn; ++i) {
        double diff = x[i] - y[i];
        diff = diff < 0.0 ? -diff : diff;
        D = diff > D ? diff : D;
    }

    return D;
}
