/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6214
 * Dataset record id: teacher::codenet_ad457e0aa1e61119_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ad457e0aa1e61119_simple_seed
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
double minko(int n, int p, const double *restrict x, const double *restrict y) {
  double d = 0.0;
  for (int i = 0; i < n; ++i) {
    const double diff = x[i] - y[i];
    d += pow(fabs(diff), (double)p);
  }
  d = pow(d, 1.0 / (double)p);
  return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minko(int n, int p, const double *restrict x, const double *restrict y)
{
  double d = 0.0;

  if (n <= 0) {
    return pow(0.0, 1.0 / (double)p);
  }

  if (p == 1 || p == 2 || p == 3 || p == 4) {
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n;) {
      size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

      vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
      vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
      vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);

      vfloat64m1_t vterm;
      if (p == 1) {
        vterm = __riscv_vfabs_v_f64m1(vdiff, vl);
      } else if (p == 2) {
        vterm = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vl);
      } else {
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
        if (p == 3) {
          vterm = __riscv_vfmul_vv_f64m1(vsq, vabs, vl);
        } else {
          vterm = __riscv_vfmul_vv_f64m1(vsq, vsq, vl);
        }
      }

      vsum = __riscv_vfadd_vv_f64m1(vsum, vterm, vl);
      i += (int)vl;
    }

    __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);

    double sum = 0.0;
    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    __riscv_vse64_v_f64m1(&sum, vred, vl1);
    d = sum;
  } else {
    for (int i = 0; i < n; ++i) {
      const double diff = x[i] - y[i];
      d += pow(fabs(diff), (double)p);
    }
  }

  d = pow(d, 1.0 / (double)p);
  return d;
}
