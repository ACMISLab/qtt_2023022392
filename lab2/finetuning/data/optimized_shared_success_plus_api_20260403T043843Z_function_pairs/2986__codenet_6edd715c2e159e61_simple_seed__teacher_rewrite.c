/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2986
 * Dataset record id: teacher::codenet_6edd715c2e159e61_simple_seed::grounded_direct_v1
 * sample_id: codenet_6edd715c2e159e61_simple_seed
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
double sub1(const double *restrict x, const double *restrict y, int n, int p) {
  double temp = 0.0;
  for (int i = 0; i < n; ++i) {
    double pow(double, double);
    double diff = x[i] - y[i];
    diff = (diff < 0.0) ? -diff : diff;
    temp += pow(diff, (double)p);
  }
  {
    double pow(double, double);
    return pow(temp, 1.0 / (double)p);
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sub1(const double *restrict x, const double *restrict y, int n, int p)
{
  double pow(double, double);

  double temp = 0.0;

  if (n > 0 && (p == 1 || p == 2 || p == 3 || p == 4)) {
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n; ) {
      size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
      vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
      vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);

      vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
      vfloat64m1_t vabs = __riscv_vfsgnjx_vv_f64m1(vdiff, vdiff, vl);

      vfloat64m1_t vpow;
      if (p == 1) {
        vpow = vabs;
      } else if (p == 2) {
        vpow = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
      } else if (p == 3) {
        vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
        vpow = __riscv_vfmul_vv_f64m1(v2, vabs, vl);
      } else {
        vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
        vpow = __riscv_vfmul_vv_f64m1(v2, v2, vl);
      }

      vacc = __riscv_vfadd_vv_f64m1(vacc, vpow, vl);

      i += (int)vl;
    }

    vfloat64m1_t vred =
        __riscv_vfredusum_vs_f64m1_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
    temp = __riscv_vfmv_f_s_f64m1_f64(vred);
  } else {
    for (int i = 0; i < n; ++i) {
      double diff = x[i] - y[i];
      diff = (diff < 0.0) ? -diff : diff;
      temp += pow(diff, (double)p);
    }
  }

  return pow(temp, 1.0 / (double)p);
}
