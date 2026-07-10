/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4003
 * Dataset record id: teacher::codenet_9a2b4e62871f4e83_simple_seed::grounded_direct_v1
 * sample_id: codenet_9a2b4e62871f4e83_simple_seed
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
double dist_fp(const float *restrict x, const float *restrict y, int n, int p) {
  extern double pow(double, double);

  double sum = 0.0;
  const double pp = (double)p;

  for (int i = 0; i < n; ++i) {
    double d = (double)x[i] - (double)y[i];
    d = (d < 0.0) ? -d : d;
    sum += pow(d, pp);
  }

  return pow(sum, 1.0 / pp);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dist_fp(const float *restrict x, const float *restrict y, int n, int p)
{
  extern double pow(double, double);

  double sum = 0.0;
  const double pp = (double)p;

  if (n > 0 && (p == 1 || p == 2 || p == 3 || p == 4)) {
    size_t i = 0;
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    while (i < (size_t)n) {
      size_t remaining = (size_t)n - i;
      size_t vl = __riscv_vsetvl_e32m1(remaining);

      vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
      vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

      vfloat64m2_t vdiff = __riscv_vfwsub_vv_f64m2(vx, vy, vl);

      vl = __riscv_vsetvl_e64m2(vl);
      vfloat64m2_t vabs = __riscv_vfabs_v_f64m2(vdiff, vl);

      vfloat64m2_t vterm;
      if (p == 1) {
        vterm = vabs;
      } else if (p == 2) {
        vterm = __riscv_vfmul_vv_f64m2(vabs, vabs, vl);
      } else if (p == 3) {
        vfloat64m2_t sq = __riscv_vfmul_vv_f64m2(vabs, vabs, vl);
        vterm = __riscv_vfmul_vv_f64m2(sq, vabs, vl);
      } else {
        vfloat64m2_t sq = __riscv_vfmul_vv_f64m2(vabs, vabs, vl);
        vterm = __riscv_vfmul_vv_f64m2(sq, sq, vl);
      }

      vsum = __riscv_vfadd_vv_f64m2_tu(vsum, vsum, vterm, vl);
      i += vl;
    }

    vlmax = __riscv_vsetvl_e64m2(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m2_f64m1(vsum, vzero, vlmax);
    sum = __riscv_vfmv_f_s_f64m1_f64(vred);
  } else {
    for (int i = 0; i < n; ++i) {
      double d = (double)x[i] - (double)y[i];
      d = (d < 0.0) ? -d : d;
      sum += pow(d, pp);
    }
  }

  return pow(sum, 1.0 / pp);
}
