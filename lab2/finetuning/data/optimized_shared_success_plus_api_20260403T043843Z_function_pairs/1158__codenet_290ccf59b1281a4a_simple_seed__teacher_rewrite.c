/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1158
 * Dataset record id: teacher::codenet_290ccf59b1281a4a_simple_seed::grounded_direct_v1
 * sample_id: codenet_290ccf59b1281a4a_simple_seed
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
double win_rate_seed_fp(double *buf, int nMaxNum, int nWinPnt)
{
  if (nMaxNum <= 0 || nWinPnt <= 0) return 0.0;
  double nWinRate = 0.0;
  for (int n = 1; n <= nMaxNum; ++n) {
    unsigned r = (unsigned)(nWinPnt - 1) / (unsigned)n;
    unsigned k = r ? (32u - (unsigned)__builtin_clz(r)) : 0u;
    double nOneRate = buf[n - 1] / (double)nMaxNum;
    nOneRate /= (double)(1u << k);
    buf[n - 1] = nOneRate;
    nWinRate += nOneRate;
  }
  return nWinRate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double win_rate_seed_fp(double *buf, int nMaxNum, int nWinPnt)
{
  if (nMaxNum <= 0 || nWinPnt <= 0) return 0.0;

  const unsigned A = (unsigned)(nWinPnt - 1);
  size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
  vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

  int n = 1;
  while (n <= nMaxNum) {
    unsigned r = A ? (A / (unsigned)n) : 0u;
    unsigned k = r ? (32u - (unsigned)__builtin_clz(r)) : 0u;

    int upper;
    if (k == 0u) {
      upper = nMaxNum;
    } else {
      unsigned denom = 1u << (k - 1u);
      unsigned uupper = A / denom;
      upper = (uupper > (unsigned)nMaxNum) ? nMaxNum : (int)uupper;
      if (upper < n) upper = n;
    }

    int idx = n - 1;
    int remaining = upper - n + 1;
    while (remaining > 0) {
      size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
      vfloat64m1_t v = __riscv_vle64_v_f64m1(buf + idx, vl);
      v = __riscv_vfdiv_vf_f64m1(v, (double)nMaxNum, vl);
      if (k != 0u) {
        v = __riscv_vfdiv_vf_f64m1(v, (double)(1u << k), vl);
      }
      __riscv_vse64_v_f64m1(buf + idx, v, vl);
      vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, v, vl);

      idx += (int)vl;
      remaining -= (int)vl;
    }

    n = upper + 1;
  }

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vres = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
  return __riscv_vfmv_f_s_f64m1_f64(vres);
}
