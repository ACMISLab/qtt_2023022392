/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5965
 * Dataset record id: teacher::codenet_ffe7ae4d07e2cfd2_simple_seed::grounded_direct_v1
 * sample_id: codenet_ffe7ae4d07e2cfd2_simple_seed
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
int count_primes_and_bias(const int *cnrvnNum, const float *restrict x, float *restrict y, int n)
{
  extern double sqrt(double);

  int rnPrmCnt = 0;

  for (int i = 0; i < n; ++i)
  {
    int num = cnrvnNum[i];

    double dSqrt = (num > 0) ? sqrt((double)num) : 0.0;
    int iMaxDiv = (int)dSqrt;

    int bPrmNo = (num >= 2);

    for (int nDiv = 2; nDiv <= iMaxDiv; ++nDiv)
    {
      bPrmNo &= (num % nDiv != 0);
    }

    rnPrmCnt += bPrmNo;
    y[i] = x[i] + (bPrmNo ? 1.0f : 0.0f);
  }

  return rnPrmCnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_and_bias(const int *cnrvnNum, const float *restrict x, float *restrict y, int n)
{
  double sqrt(double);

  if (n <= 0) {
    return 0;
  }

  const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
  vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

  for (int i = 0; i < n;) {
    const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

    int32_t prime_buf[vl];

    for (size_t j = 0; j < vl; ++j) {
      const int num = cnrvnNum[i + (int)j];

      const double dSqrt = (num > 0) ? sqrt((double)num) : 0.0;
      const int iMaxDiv = (int)dSqrt;

      int bPrmNo = (num >= 2);
      for (int nDiv = 2; nDiv <= iMaxDiv; ++nDiv) {
        bPrmNo &= (num % nDiv != 0);
      }

      prime_buf[j] = (int32_t)bPrmNo;
    }

    const vint32m1_t vprm = __riscv_vle32_v_i32m1(prime_buf, vl);
    vcnt = __riscv_vadd_vv_i32m1(vcnt, vprm, vl);

    const vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    const vfloat32m1_t vb = __riscv_vfcvt_f_x_v_f32m1(vprm, vl);
    const vfloat32m1_t vout = __riscv_vfadd_vv_f32m1(vx, vb, vl);
    __riscv_vse32_v_f32m1(y + i, vout, vl);

    i += (int)vl;
  }

  const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
  const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero, vlmax);
  int32_t sum = 0;
  __riscv_vse32_v_i32m1(&sum, vred, 1);
  return (int)sum;
}
