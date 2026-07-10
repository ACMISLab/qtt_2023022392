/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6333
 * Dataset record id: teacher::codenet_4a8ba938b20b2be1_simple_seed::skeleton_first_v1
 * sample_id: codenet_4a8ba938b20b2be1_simple_seed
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
double chebychevDist(int n, const double *restrict x, const double *restrict y) {
    double maxv = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        double ad = (d < 0.0) ? -d : d;
        maxv = (ad > maxv) ? ad : maxv;
    }
    return maxv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double chebychevDist(int n, const double *restrict x, const double *restrict y)
{
    if (n <= 0) {
        return 0.0;
    }

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);

    size_t i = 0;
    vfloat64m1_t vx0 = __riscv_vle64_v_f64m1(x, vlmax);
    vfloat64m1_t vy0 = __riscv_vle64_v_f64m1(y, vlmax);
    vfloat64m1_t vd0 = __riscv_vfsub_vv_f64m1(vx0, vy0, vlmax);
    vfloat64m1_t vmax = __riscv_vfabs_v_f64m1(vd0, vlmax);
    i = vlmax;

    for (; i + vlmax <= (size_t)n; i += vlmax) {
        vfloat64m1_t vxv = __riscv_vle64_v_f64m1(x + i, vlmax);
        vfloat64m1_t vyv = __riscv_vle64_v_f64m1(y + i, vlmax);
        vfloat64m1_t vdv = __riscv_vfsub_vv_f64m1(vxv, vyv, vlmax);
        vfloat64m1_t vav = __riscv_vfabs_v_f64m1(vdv, vlmax);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vav, vlmax);
    }

    if (i < (size_t)n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)n - i);
        vfloat64m1_t vxv = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vyv = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vdv = __riscv_vfsub_vv_f64m1(vxv, vyv, vl);
        vfloat64m1_t vav = __riscv_vfabs_v_f64m1(vdv, vl);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vav, vl);
    }

    vfloat64m1_t vinit = __riscv_vfmv_s_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
