/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4550
 * Dataset record id: teacher::codenet_afeeecbb06ec53a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_afeeecbb06ec53a9_simple_seed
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
void codenet_simple_seed_fp_v1(const int *restrict vnBorder, int nPower, int nMaxNum, int n, float *restrict out)
{
  double nOneRate = 0.0;
  int p1 = (nPower > 0) ? nPower : 0;
  int p0 = (nPower > 0) ? (nPower - 1) : 0;

  int nNum = vnBorder[p1];
  int limA = vnBorder[p0];
  int limB = nMaxNum + 1;
  int limit = (limA < limB) ? limA : limB;

  double inv = (nMaxNum != 0) ? (1.0 / (double)nMaxNum) : 0.0;

  while (nNum < limit)
  {
    nOneRate += inv;
    nNum++;
  }

  for (int k = 0; k < nPower; k++)
    nOneRate *= 0.5;

  for (int i = 0; i < n; i++)
    out[i] = (float)nOneRate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const int *restrict vnBorder, int nPower, int nMaxNum, int n, float *restrict out)
{
  int p1 = (nPower > 0) ? nPower : 0;
  int p0 = (nPower > 0) ? (nPower - 1) : 0;

  int nNum = vnBorder[p1];
  int limA = vnBorder[p0];
  int limB = nMaxNum + 1;
  int limit = (limA < limB) ? limA : limB;

  double inv = (nMaxNum != 0) ? (1.0 / (double)nMaxNum) : 0.0;

  int diff = limit - nNum;
  double nOneRate = (diff > 0) ? ((double)diff * inv) : 0.0;

  for (int k = 0; k < nPower; k++)
    nOneRate *= 0.5;

  float fv = (float)nOneRate;
  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
    vfloat32m8_t v = __riscv_vfmv_v_f_f32m8(fv, vl);
    __riscv_vse32_v_f32m8(out + i, v, vl);
    i += (int)vl;
  }
}
