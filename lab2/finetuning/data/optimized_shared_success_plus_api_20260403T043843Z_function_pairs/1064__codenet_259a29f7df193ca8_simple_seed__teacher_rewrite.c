/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1064
 * Dataset record id: teacher::codenet_259a29f7df193ca8_simple_seed::grounded_direct_v1
 * sample_id: codenet_259a29f7df193ca8_simple_seed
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
void codenet_simple_seed_fp_v1(float *restrict dst,
                               const float *restrict src,
                               int n,
                               const int *restrict vnBorder,
                               int nPower,
                               int nMaxNum)
{
  double nOneRate = 0.0;
  int nNum = vnBorder[nPower];

  int limit = vnBorder[nPower - 1];
  int max_plus = nMaxNum + 1;
  if (limit > max_plus) limit = max_plus;

  while (nNum < limit)
  {
    nOneRate += 1.0 / (double)nMaxNum;
    nNum++;
  }

  for (int k = 0; k < nPower; k++)
    nOneRate *= (1.0 / 2.0);

  float rate = (float)nOneRate;
  for (int i = 0; i < n; ++i)
    dst[i] = src[i] * rate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(float *restrict dst,
                               const float *restrict src,
                               int n,
                               const int *restrict vnBorder,
                               int nPower,
                               int nMaxNum)
{
  double nOneRate = 0.0;
  int nNum = vnBorder[nPower];

  int limit = vnBorder[nPower - 1];
  int max_plus = nMaxNum + 1;
  if (limit > max_plus) limit = max_plus;

  while (nNum < limit)
  {
    nOneRate += 1.0 / (double)nMaxNum;
    nNum++;
  }

  for (int k = 0; k < nPower; k++)
    nOneRate *= (1.0 / 2.0);

  float rate = (float)nOneRate;

  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
    vfloat32m8_t v = __riscv_vle32_v_f32m8(src + i, vl);
    v = __riscv_vfmul_vf_f32m8(v, rate, vl);
    __riscv_vse32_v_f32m8(dst + i, v, vl);
    i += (int)vl;
  }
}
