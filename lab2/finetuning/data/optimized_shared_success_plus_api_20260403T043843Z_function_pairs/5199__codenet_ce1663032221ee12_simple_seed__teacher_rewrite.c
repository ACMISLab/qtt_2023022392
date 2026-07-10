/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5199
 * Dataset record id: teacher::codenet_ce1663032221ee12_simple_seed::grounded_direct_v1
 * sample_id: codenet_ce1663032221ee12_simple_seed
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
double std_dev(int n, const float *restrict scr) {
  if (n <= 0) return 0.0;

  double ave = 0.0, a = 0.0;
  for (int i = 0; i < n; ++i) ave += (double)scr[i];
  ave /= (double)n;

  for (int i = 0; i < n; ++i) {
    double d = (double)scr[i] - ave;
    a += d * d;
  }

  a /= (double)n;
  extern double sqrt(double);
  return sqrt(a);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double std_dev(int n, const float *restrict scr)
{
  if (n <= 0) return 0.0;

  size_t vl = __riscv_vsetvl_e32m2((size_t)n);
  vfloat64m4_t vsum = __riscv_vfmv_v_f_f64m4(0.0, vl);

  int i = 0;
  int n_vec = n - (n % (int)vl);
  for (; i < n_vec; i += (int)vl) {
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(scr + i, vl);
    vfloat64m4_t vx64 = __riscv_vfwcvt_f_f_v_f64m4(vx, vl);
    vsum = __riscv_vfadd_vv_f64m4(vsum, vx64, vl);
  }

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  vfloat64m1_t vsum_r = __riscv_vfredusum_vs_f64m4_f64m1(vsum, vzero, vl);
  double sum = __riscv_vfmv_f_s_f64m1_f64(vsum_r);
  for (; i < n; ++i) sum += (double)scr[i];

  double ave = sum / (double)n;

  vfloat64m4_t vss = __riscv_vfmv_v_f_f64m4(0.0, vl);
  i = 0;
  for (; i < n_vec; i += (int)vl) {
    vfloat32m2_t vx = __riscv_vle32_v_f32m2(scr + i, vl);
    vfloat64m4_t vx64 = __riscv_vfwcvt_f_f_v_f64m4(vx, vl);
    vfloat64m4_t vdx = __riscv_vfsub_vf_f64m4(vx64, ave, vl);
    vss = __riscv_vfmacc_vv_f64m4(vss, vdx, vdx, vl);
  }

  vfloat64m1_t vss_r = __riscv_vfredusum_vs_f64m4_f64m1(vss, vzero, vl);
  double ss = __riscv_vfmv_f_s_f64m1_f64(vss_r);
  for (; i < n; ++i) {
    double d = (double)scr[i] - ave;
    ss += d * d;
  }

  ss /= (double)n;
  extern double sqrt(double);
  return sqrt(ss);
}
