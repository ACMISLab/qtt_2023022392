/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4963
 * Dataset record id: teacher::codenet_c226286be120ceed_simple_seed::grounded_direct_v1
 * sample_id: codenet_c226286be120ceed_simple_seed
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
double rvv_codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n,
                                     const int *restrict borders, int border_count, int nMaxNum)
{
  double nWinRate = 0.0;

  if (border_count > 1 && nMaxNum > 0) {
    for (int nPower = border_count - 1; nPower > 0; --nPower) {
      int nNum = borders[nPower];
      int limit1 = borders[nPower - 1];
      int limit2 = nMaxNum + 1;
      int limit = (limit1 < limit2) ? limit1 : limit2;

      int count = limit - nNum;
      if (count > 0) {
        double nOneRate = (double)count * (1.0 / (double)nMaxNum);
        for (int k = 0; k < nPower; ++k) nOneRate *= 0.5;
        nWinRate += nOneRate;
      }
    }

    if (nMaxNum >= borders[0]) {
    }
  }

  float win = (float)nWinRate;
  for (int i = 0; i < n; ++i) {
    out[i] = in[i] * win;
  }

  return nWinRate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n, const int *restrict borders, int border_count, int nMaxNum)
{
  double nWinRate = 0.0;

  if (border_count > 1 && nMaxNum > 0) {
    for (int nPower = border_count - 1; nPower > 0; --nPower) {
      int nNum = borders[nPower];
      int limit1 = borders[nPower - 1];
      int limit2 = nMaxNum + 1;
      int limit = (limit1 < limit2) ? limit1 : limit2;

      int count = limit - nNum;
      if (count > 0) {
        double nOneRate = (double)count * (1.0 / (double)nMaxNum);
        for (int k = 0; k < nPower; ++k) nOneRate *= 0.5;
        nWinRate += nOneRate;
      }
    }
  }

  float win = (float)nWinRate;

  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
    vfloat32m8_t vin = __riscv_vle32_v_f32m8(in + i, vl);
    vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vin, win, vl);
    __riscv_vse32_v_f32m8(out + i, vout, vl);
    i += (int)vl;
  }

  return nWinRate;
}
