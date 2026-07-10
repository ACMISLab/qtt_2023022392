/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4253
 * Dataset record id: teacher::codenet_a3678e0efc41c824_simple_seed::grounded_direct_v1
 * sample_id: codenet_a3678e0efc41c824_simple_seed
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
double rvv_simple_seed_fp_v1(const int *restrict vnBorder, int border_size, int nMaxNum,
                             const float *restrict in, float *restrict out, int n)
{
  double nWinRate = 0.0;

  if (!vnBorder || border_size <= 0 || !in || !out || n <= 0) return 0.0;

  for (int nPower = border_size - 1; nPower > 0; --nPower)
  {
    double nOneRate = 0.0;
    int nNum = vnBorder[nPower];

    int upper = vnBorder[nPower - 1];
    int cap = nMaxNum + 1;
    int bound = (upper < cap) ? upper : cap;

    if (nNum < bound)
    {
      double inc = 1.0 / (double)nMaxNum;
      nOneRate = inc * (double)(bound - nNum);
    }

    for (int k = 0; k < nPower; ++k) nOneRate *= 0.5;

    nWinRate += nOneRate;
  }

  if (nMaxNum >= vnBorder[0])
  {
    nWinRate = 1.0;
  }

  float scale = (float)nWinRate;
  for (int i = 0; i < n; ++i)
  {
    out[i] = in[i] * scale;
  }

  return nWinRate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>

double rvv_simple_seed_fp_v1(const int *restrict vnBorder, int border_size, int nMaxNum,
                             const float *restrict in, float *restrict out, int n)
{
    double nWinRate = 0.0;

    if (!vnBorder || border_size <= 0 || !in || !out || n <= 0) return 0.0;

    for (int nPower = border_size - 1; nPower > 0; --nPower) {
        double nOneRate = 0.0;
        int nNum = vnBorder[nPower];

        int upper = vnBorder[nPower - 1];
        int cap = nMaxNum + 1;
        int bound = (upper < cap) ? upper : cap;

        if (nNum < bound) {
            double inc = 1.0 / (double)nMaxNum;
            nOneRate = inc * (double)(bound - nNum);
        }

        for (int k = 0; k < nPower; ++k) nOneRate *= 0.5;

        nWinRate += nOneRate;
    }

    if (nMaxNum >= vnBorder[0]) {
        nWinRate = 1.0;
    }

    float scale = (float)nWinRate;
    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vfloat32m4_t vin = __riscv_vle32_v_f32m4(in + i, vl);
        vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vin, scale, vl);
        __riscv_vse32_v_f32m4(out + i, vout, vl);
        i += (int)vl;
    }

    return nWinRate;
}
