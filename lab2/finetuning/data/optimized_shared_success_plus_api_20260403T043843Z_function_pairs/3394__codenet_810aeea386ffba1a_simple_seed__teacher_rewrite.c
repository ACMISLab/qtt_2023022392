/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3394
 * Dataset record id: teacher::codenet_810aeea386ffba1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_810aeea386ffba1a_simple_seed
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
double standard_deviation(const double *restrict s, double m, int n) {
  double sum_ = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = s[i] - m;
    sum_ += d * d;
  }
  return n > 0 ? (sum_ / (double)n) : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double standard_deviation(const double *restrict s, double m, int n)
{
  if (n <= 0) return 0.0;

  size_t i = 0;
  size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
  vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

  for (; i + vlmax <= (size_t)n; i += vlmax) {
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vlmax);
    vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, m, vlmax);
    vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vlmax);
    vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vlmax);
  }

  if (i < (size_t)n) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)n - i);
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vl);
    vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, m, vl);
    vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
    vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
  }

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
  double sum_ = __riscv_vfmv_f_s_f64m1_f64(vred);
  return sum_ / (double)n;
}
