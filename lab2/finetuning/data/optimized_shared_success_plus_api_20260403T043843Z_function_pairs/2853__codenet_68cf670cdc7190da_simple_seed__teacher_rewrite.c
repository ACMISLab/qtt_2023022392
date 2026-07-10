/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2853
 * Dataset record id: teacher::codenet_68cf670cdc7190da_simple_seed::grounded_direct_v1
 * sample_id: codenet_68cf670cdc7190da_simple_seed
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
double chebyshev_distance(const double *restrict x, const double *restrict y, int size) {
  double dis = -1.0;
  for (int i = 0; i < size; ++i) {
    double diff = x[i] - y[i];
    double temp = (diff < 0.0) ? -diff : diff;
    dis = (temp > dis) ? temp : dis;
  }
  return dis;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double chebyshev_distance(const double *restrict x, const double *restrict y, int size)
{
    if (size <= 0) return -1.0;

    size_t n = (size_t)size;
    size_t vlmax = __riscv_vsetvl_e64m1(n);

    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(-1.0, vlmax);

    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);

        vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vl);
        i += vl;
    }

    double buf[vlmax];
    __riscv_vse64_v_f64m1(buf, vmax, vlmax);

    double dis = buf[0];
    for (size_t j = 1; j < vlmax; ++j) {
        double t = buf[j];
        if (t > dis) dis = t;
    }
    return dis;
}
