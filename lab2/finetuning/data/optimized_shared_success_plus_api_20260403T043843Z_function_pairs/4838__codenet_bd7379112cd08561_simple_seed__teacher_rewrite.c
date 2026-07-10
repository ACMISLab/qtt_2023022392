/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4838
 * Dataset record id: teacher::codenet_bd7379112cd08561_simple_seed::grounded_direct_v1
 * sample_id: codenet_bd7379112cd08561_simple_seed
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
float affine_clamp_sum_f32(float *a, int n, float scale, float offset, float lo, float hi) {
  int i = 0;
  float sum = 0.0f;
  while (i < n) {
    float v = a[i];
    v = v * scale + offset;
    v = v < lo ? lo : v;
    v = v > hi ? hi : v;
    a[i] = v;
    sum += v;
    i += 1;
  }
  return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float affine_clamp_sum_f32(float *a, int n, float scale, float offset, float lo, float hi)
{
  if (n <= 0) return 0.0f;

  size_t vl = __riscv_vsetvl_e32m1((size_t)n);
  vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
  vfloat32m1_t vacc = vzero;

  int i = 0;
  for (; i + (int)vl <= n; i += (int)vl) {
    vfloat32m1_t v = __riscv_vle32_v_f32m1(a + i, vl);
    v = __riscv_vfmul_vf_f32m1(v, scale, vl);
    v = __riscv_vfadd_vf_f32m1(v, offset, vl);

    vbool32_t m_lo = __riscv_vmflt_vf_f32m1_b32(v, lo, vl);
    v = __riscv_vfmerge_vfm_f32m1(v, lo, m_lo, vl);
    vbool32_t m_hi = __riscv_vmfgt_vf_f32m1_b32(v, hi, vl);
    v = __riscv_vfmerge_vfm_f32m1(v, hi, m_hi, vl);

    __riscv_vse32_v_f32m1(a + i, v, vl);
    vacc = __riscv_vfadd_vv_f32m1(vacc, v, vl);
  }

  vfloat32m1_t vres = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vl);
  float sum = __riscv_vfmv_f_s_f32m1_f32(vres);

  for (; i < n; ++i) {
    float v = a[i];
    v = v * scale + offset;
    v = v < lo ? lo : v;
    v = v > hi ? hi : v;
    a[i] = v;
    sum += v;
  }

  return sum;
}
