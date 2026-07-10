/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0786
 * Dataset record id: teacher::codenet_102c52c0583d43c1_simple_seed::grounded_direct_v1
 * sample_id: codenet_102c52c0583d43c1_simple_seed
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
float avg(const int *restrict a, int n) {
  float mean = 0.0f;
  for (int i = 0; i < n; ++i) {
    mean += (float)a[i];
  }
  mean /= (float)n;
  return mean;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float avg(const int *restrict a, int n)
{
  float sum = 0.0f;
  if (n <= 0) {
    sum /= (float)n;
    return sum;
  }

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
  vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
    vint32m1_t vi = __riscv_vle32_v_i32m1((const int32_t *)a + i, vl);
    vfloat32m1_t vf = __riscv_vfcvt_f_x_v_f32m1(vi, vl);
    vacc = __riscv_vfadd_vv_f32m1(vacc, vf, vl);
    i += (int)vl;
  }

  vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
  vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
  __riscv_vse32_v_f32m1(&sum, vred, 1);

  sum /= (float)n;
  return sum;
}
