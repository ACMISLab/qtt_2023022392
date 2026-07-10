/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5632
 * Dataset record id: teacher::codenet_e39654fb9734e768_simple_seed::grounded_direct_v1
 * sample_id: codenet_e39654fb9734e768_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double simple_seed_fp_transform(float *dst, const float *src, int n, float scale, float bias) {
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    float x = src[i];
    float y = x * scale + bias;
    dst[i] = y;
    acc += (double)(y * y);
  }
  return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp_transform(float *dst, const float *src, int n, float scale, float bias)
{
  if (n <= 0) return 0.0;

  size_t vl_acc = __riscv_vsetvl_e32m1((size_t)n);
  vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vl_acc);

  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
    vfloat32m1_t vx = __riscv_vle32_v_f32m1((const float *)(src + i), vl);
    vfloat32m1_t vy = __riscv_vfmul_vf_f32m1(vx, scale, vl);
    vy = __riscv_vfadd_vf_f32m1(vy, bias, vl);
    __riscv_vse32_v_f32m1((float *)(dst + i), vy, vl);

    vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vy, vy, vl);
    vfloat64m2_t vwsq = __riscv_vfwcvt_f_f_v_f64m2(vsq, vl);
    vacc = __riscv_vfadd_vv_f64m2_tu(vacc, vacc, vwsq, vl);

    i += (int)vl;
  }

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vl_acc);
  return __riscv_vfmv_f_s_f64m1_f64(vred);
}
