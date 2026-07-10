/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0813
 * Dataset record id: teacher::codenet_11ed5a554b78a660_simple_seed::grounded_direct_v1
 * sample_id: codenet_11ed5a554b78a660_simple_seed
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
double simple_seed(const float *restrict y, const float *restrict z, int n)
{
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = (double)y[i] - (double)z[i];
    sum += d * d;
  }
  return __builtin_sqrt(sum);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const float *restrict y, const float *restrict z, int n)
{
  if (n <= 0) return 0.0;
  const size_t un = (size_t)n;

  size_t i = 0;
  const size_t vlmax = __riscv_vsetvl_e32m1(un);
  vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

  while (i < un) {
    const size_t vl = __riscv_vsetvl_e32m1(un - i);

    const vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
    const vfloat32m1_t vz = __riscv_vle32_v_f32m1(z + i, vl);

    const vfloat64m2_t dy = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
    const vfloat64m2_t dz = __riscv_vfwcvt_f_f_v_f64m2(vz, vl);
    const vfloat64m2_t diff = __riscv_vfsub_vv_f64m2(dy, dz, vl);
    const vfloat64m2_t sq = __riscv_vfmul_vv_f64m2(diff, diff, vl);
    vacc = __riscv_vfadd_vv_f64m2(vacc, sq, vl);

    i += vl;
  }

  const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  const vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
  const double sum = __riscv_vfmv_f_s_f64m1_f64(vred);
  return __builtin_sqrt(sum);
}
