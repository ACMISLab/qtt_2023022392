/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5760
 * Dataset record id: teacher::codenet_ed714402129756c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_ed714402129756c0_simple_seed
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
double rvv_simple_seed_fp_v1(const double *restrict scr, int n) {
  if (n <= 0) return 0.0;

  double ave = 0.0, a = 0.0;
  for (int i = 0; i < n; ++i) ave += scr[i];
  ave /= (double)n;

  for (int i = 0; i < n; ++i) {
    double d = scr[i] - ave;
    a += d * d;
  }

  double x = a / (double)n;
  if (x <= 0.0) return 0.0;

  double y = x;
  for (int k = 0; k < 8; ++k) y = 0.5 * (y + x / y);
  return y;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(const double *restrict scr, int n)
{
  if (n <= 0) return 0.0;

  size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
  int vec_n = n - (n % (int)vlmax);

  vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  for (int i = 0; i < vec_n; i += (int)vlmax) {
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(scr + i, vlmax);
    vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vlmax);
  }

  double sum = 0.0;
  for (int i = vec_n; i < n; ++i) sum += scr[i];

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vred_sum = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
  double vec_sum = 0.0;
  __riscv_vse64_v_f64m1(&vec_sum, vred_sum, 1);
  sum += vec_sum;

  double ave = sum / (double)n;

  vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  for (int i = 0; i < vec_n; i += (int)vlmax) {
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(scr + i, vlmax);
    vfloat64m1_t vdiff = __riscv_vfadd_vf_f64m1(vx, -ave, vlmax);
    vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vdiff, vdiff, vlmax);
    vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vlmax);
  }

  double a = 0.0;
  for (int i = vec_n; i < n; ++i) {
    double d = scr[i] - ave;
    a += d * d;
  }

  vfloat64m1_t vred_a = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
  double vec_a = 0.0;
  __riscv_vse64_v_f64m1(&vec_a, vred_a, 1);
  a += vec_a;

  double x = a / (double)n;
  if (x <= 0.0) return 0.0;

  double y = x;
  for (int k = 0; k < 8; ++k) y = 0.5 * (y + x / y);
  return y;
}
