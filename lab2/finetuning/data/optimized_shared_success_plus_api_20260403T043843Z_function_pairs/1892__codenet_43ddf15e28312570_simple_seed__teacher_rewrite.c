/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1892
 * Dataset record id: teacher::codenet_43ddf15e28312570_simple_seed::grounded_direct_v1
 * sample_id: codenet_43ddf15e28312570_simple_seed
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
double siguma2(double *restrict s, int n) {
  if (n <= 0) return 0.0;

  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += s[i];
  }
  double avg = sum / (double)n;

  sum = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = s[i] - avg;
    sum += d * d;
  }

  return sum / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double siguma2(double *restrict s, int n)
{
  if (n <= 0) return 0.0;

  const size_t vlmax = __riscv_vsetvlmax_e64m1();
  const int step = (int)vlmax;

  vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  int i = 0;
  int n_vec = (step > 0) ? (n - (n % step)) : 0;
  for (; i < n_vec; i += step) {
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vlmax);
    vsum = __riscv_vfadd_vv_f64m1(vsum, vx, vlmax);
  }

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
  double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
  for (; i < n; ++i) {
    sum += s[i];
  }

  double avg = sum / (double)n;

  vfloat64m1_t vss = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  i = 0;
  for (; i < n_vec; i += step) {
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(s + i, vlmax);
    vfloat64m1_t vd = __riscv_vfsub_vf_f64m1(vx, avg, vlmax);
    vfloat64m1_t vq = __riscv_vfmul_vv_f64m1(vd, vd, vlmax);
    vss = __riscv_vfadd_vv_f64m1(vss, vq, vlmax);
  }
  vred = __riscv_vfredusum_vs_f64m1_f64m1(vss, vzero, vlmax);
  double ss = __riscv_vfmv_f_s_f64m1_f64(vred);
  for (; i < n; ++i) {
    double d = s[i] - avg;
    ss += d * d;
  }

  return ss / (double)n;
}
