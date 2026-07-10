/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6078
 * Dataset record id: teacher::codenet_5b54d2589fcf92a2_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5b54d2589fcf92a2_simple_seed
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
double codenet_simple_seed_fp_v1(double *restrict out, int n, int k) {
  double ans = 0.0;
  for (int i = 1; i <= n; ++i) {
    double t = 1.0 / (double)n;
    int x = i;
    while (x < k) {
      x *= 2;
      t *= 0.5;
    }
    out[i - 1] = t;
    ans += t;
  }
  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(double *restrict out, int n, int k)
{
  static const double pow2_neg_f64[32] = {
      0x1p+0,  0x1p-1,  0x1p-2,  0x1p-3,  0x1p-4,  0x1p-5,  0x1p-6,  0x1p-7,
      0x1p-8,  0x1p-9,  0x1p-10, 0x1p-11, 0x1p-12, 0x1p-13, 0x1p-14, 0x1p-15,
      0x1p-16, 0x1p-17, 0x1p-18, 0x1p-19, 0x1p-20, 0x1p-21, 0x1p-22, 0x1p-23,
      0x1p-24, 0x1p-25, 0x1p-26, 0x1p-27, 0x1p-28, 0x1p-29, 0x1p-30, 0x1p-31,
  };

  if (n <= 0) {
    return 0.0;
  }

  const double invn = 1.0 / (double)n;

  size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
  vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

  for (int base = 0; base < n;) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - base));
    double factors[vl];

    for (size_t j = 0; j < vl; ++j) {
      int i = base + (int)j + 1;
      int m = 0;
      if (k > i && k > 0) {
        unsigned uu_i = (unsigned)i;
        unsigned uu_k = (unsigned)k;
        unsigned q = (uu_k + uu_i - 1u) / uu_i;
        if (q > 1u) {
          unsigned qm1 = q - 1u;
          m = (int)((8u * (unsigned)sizeof(unsigned)) - (unsigned)__builtin_clz(qm1));
          if ((unsigned)m > 31u) {
            m = 31;
          }
        }
      }
      factors[j] = pow2_neg_f64[(unsigned)m];
    }

    vfloat64m1_t vf = __riscv_vle64_v_f64m1(factors, vl);
    vfloat64m1_t vt = __riscv_vfmul_vf_f64m1(vf, invn, vl);

    __riscv_vse64_v_f64m1(out + base, vt, vl);
    vsum = __riscv_vfadd_vv_f64m1_tu(vsum, vsum, vt, vl);

    base += (int)vl;
  }

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
  vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
  double ans;
  __riscv_vse64_v_f64m1(&ans, vres, 1);
  return ans;
}
