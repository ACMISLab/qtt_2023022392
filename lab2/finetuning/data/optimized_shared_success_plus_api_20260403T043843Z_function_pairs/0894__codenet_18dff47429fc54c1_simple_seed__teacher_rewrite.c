/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0894
 * Dataset record id: teacher::codenet_18dff47429fc54c1_simple_seed::grounded_direct_v1
 * sample_id: codenet_18dff47429fc54c1_simple_seed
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
float getDividend(int n, int m, int p, const float *restrict array) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += (double)array[i] * 100.0;
  }
  sum -= sum * (double)p / 100.0;
  const float denom = array[m - 1];
  return (denom == 0.0f) ? 0.0f : (float)(sum / (double)denom);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float getDividend(int n, int m, int p, const float *restrict array)
{
  double sum = 0.0;

  if (n > 0) {
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    int i = 0;
    const int vlmax_i = (int)vlmax;
    for (; i + vlmax_i <= n; i += vlmax_i) {
      vfloat32m1_t vx = __riscv_vle32_v_f32m1(array + i, vlmax);
      vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(vx, vlmax);
      vd = __riscv_vfmul_vf_f64m2(vd, 100.0, vlmax);
      vacc = __riscv_vfadd_vv_f64m2(vacc, vd, vlmax);
    }

    size_t vl1 = __riscv_vsetvl_e64m1((size_t)1);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl1);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    __riscv_vse64_v_f64m1(&sum, vred, vl1);

    for (; i < n; ++i) {
      sum += (double)array[i] * 100.0;
    }
  }

  sum -= sum * (double)p / 100.0;

  const float denom = array[m - 1];
  return (denom == 0.0f) ? 0.0f : (float)(sum / (double)denom);
}
