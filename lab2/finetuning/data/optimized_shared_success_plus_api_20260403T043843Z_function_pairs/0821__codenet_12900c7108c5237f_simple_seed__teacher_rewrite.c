/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0821
 * Dataset record id: teacher::codenet_12900c7108c5237f_simple_seed::grounded_direct_v1
 * sample_id: codenet_12900c7108c5237f_simple_seed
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
double lp_distance_f64(const double *restrict x, const double *restrict y, int n, double p) {
  double pow(double, double);
  double fabs(double);

  double ret = 0.0;
  for (int i = 0; i < n; ++i) {
    double diff = x[i] - y[i];
    ret += pow(fabs(diff), p);
  }
  ret = pow(ret, 1.0 / p);
  return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double lp_distance_f64(const double *restrict x, const double *restrict y, int n, double p)
{
  double pow(double, double);
  double fabs(double);

  if (p == 1.0 || p == 2.0) {
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
      vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
      vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);
      vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);

      if (p == 1.0) {
        vdiff = __riscv_vfsgnjx_vv_f64m1(vdiff, vdiff, vlmax);
      } else {
        vdiff = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vlmax);
      }
      vsum = __riscv_vfadd_vv_f64m1(vsum, vdiff, vlmax);
    }

    double tail = 0.0;
    for (; i < n; ++i) {
      double diff = x[i] - y[i];
      if (p == 1.0) {
        tail += fabs(diff);
      } else {
        tail += diff * diff;
      }
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = 0.0;
    __riscv_vse64_v_f64m1(&sum, vred, 1);

    sum += tail;
    if (p == 1.0) {
      return sum;
    }
    return pow(sum, 0.5);
  }

  double ret = 0.0;
  for (int i = 0; i < n; ++i) {
    double diff = x[i] - y[i];
    ret += pow(fabs(diff), p);
  }

  return pow(ret, 1.0 / p);
}
