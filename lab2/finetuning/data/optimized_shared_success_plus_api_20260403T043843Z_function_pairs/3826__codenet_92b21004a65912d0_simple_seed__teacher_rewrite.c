/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3826
 * Dataset record id: teacher::codenet_92b21004a65912d0_simple_seed::grounded_direct_v1
 * sample_id: codenet_92b21004a65912d0_simple_seed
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
float simple_seed_fp(const float *a, const float *b, float *out, int n, float alpha, float beta) {
  if (n <= 0) return 0.0f;
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) {
    float v = (*(a + i)) * alpha + (*(b + i)) * beta;
    *(out + i) = v;
    acc += v;
  }
  return acc / (float)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float simple_seed_fp(const float *a, const float *b, float *out, int n, float alpha, float beta)
{
  if (n <= 0) return 0.0f;

  size_t vlmax = __riscv_vsetvl_e32m8((size_t)n);
  vfloat32m8_t vacc = __riscv_vfmv_v_f_f32m8(0.0f, vlmax);

  int i = 0;
  for (; i + (int)vlmax <= n; i += (int)vlmax) {
    vfloat32m8_t va = __riscv_vle32_v_f32m8(a + i, vlmax);
    vfloat32m8_t vb = __riscv_vle32_v_f32m8(b + i, vlmax);

    vfloat32m8_t vtmp = __riscv_vfmul_vf_f32m8(va, alpha, vlmax);
    vfloat32m8_t vout = __riscv_vfmacc_vf_f32m8(vtmp, beta, vb, vlmax);

    __riscv_vse32_v_f32m8(out + i, vout, vlmax);
    vacc = __riscv_vfadd_vv_f32m8(vacc, vout, vlmax);
  }

  float acc = 0.0f;
  {
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m8_f32m1(vacc, vzero, vlmax);
    acc = __riscv_vfmv_f_s_f32m1_f32(vred);
  }

  for (; i < n; ++i) {
    float v = a[i] * alpha + b[i] * beta;
    out[i] = v;
    acc += v;
  }

  return acc / (float)n;
}
