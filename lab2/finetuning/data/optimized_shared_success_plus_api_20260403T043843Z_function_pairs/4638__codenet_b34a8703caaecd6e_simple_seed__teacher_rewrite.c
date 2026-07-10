/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4638
 * Dataset record id: teacher::codenet_b34a8703caaecd6e_simple_seed::grounded_direct_v1
 * sample_id: codenet_b34a8703caaecd6e_simple_seed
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
double rvv_simple_seed_fp_v1(const double *restrict d, int n, double k) {
  double pow(double, double);
  double distance = 0.0;
  for (int i = 0; i < n; ++i) {
    distance += pow(d[i], k);
  }
  return pow(distance, 1.0 / k);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(const double *restrict d, int n, double k)
{
  double pow(double, double);

  double distance = 0.0;

  if (n > 0 && k == 2.0) {
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n;) {
      size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
      vfloat64m1_t vd = __riscv_vle64_v_f64m1(d + i, vl);
      vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
      vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, vsq, vl);
      i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    distance = __riscv_vfmv_f_s_f64m1_f64(vred);
    return pow(distance, 1.0 / k);
  }

  for (int i = 0; i < n; ++i) {
    distance += pow(d[i], k);
  }
  return pow(distance, 1.0 / k);
}
