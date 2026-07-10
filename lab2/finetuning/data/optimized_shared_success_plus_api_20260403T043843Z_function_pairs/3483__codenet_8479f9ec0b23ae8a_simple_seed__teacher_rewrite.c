/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3483
 * Dataset record id: teacher::codenet_8479f9ec0b23ae8a_simple_seed::grounded_direct_v1
 * sample_id: codenet_8479f9ec0b23ae8a_simple_seed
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
_Bool isOK(long long x, const float *restrict A, int N, long long K) {
  long long sum = 0;
  for (int i = 0; i < N; i++) {
    long double v = ((long double)A[i] / (long double)x) - 1.0L;
    long long c = (long long)v;
    if ((long double)c < v) c += 1;
    sum += c;
  }
  if (K >= sum) return 1;
  return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool isOK(long long x, const float *restrict A, int N, long long K)
{
  if (N <= 0) return (K >= 0);

  if (x == 0) {
    long long sum = 0;
    for (int i = 0; i < N; i++) {
      long double v = ((long double)A[i] / (long double)x) - 1.0L;
      long long c = (long long)v;
      if ((long double)c < v) c += 1;
      sum += c;
    }
    return (K >= sum);
  }

  const size_t vlmax = __riscv_vsetvlmax_e32m1();
  vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

  const double dx = (double)x;

  int i = 0;
  for (; i + (int)vlmax <= N; i += (int)vlmax) {
    vfloat32m1_t vf = __riscv_vle32_v_f32m1(A + i, vlmax);
    vfloat64m2_t vd = __riscv_vfwcvt_f_f_v_f64m2(vf, vlmax);
    vfloat64m2_t vq = __riscv_vfdiv_vf_f64m2(vd, dx, vlmax);
    vfloat64m2_t v = __riscv_vfadd_vf_f64m2(vq, -1.0, vlmax);

    vint64m2_t c = __riscv_vfcvt_rtz_x_f_v_i64m2(v, vlmax);
    vfloat64m2_t cf = __riscv_vfcvt_f_x_v_f64m2(c, vlmax);
    vbool32_t mask_inc = __riscv_vmflt_vv_f64m2_b32(cf, v, vlmax);
    c = __riscv_vadd_vx_i64m2_m(mask_inc, c, 1, vlmax);

    vsum = __riscv_vadd_vv_i64m2(vsum, c, vlmax);
  }

  vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
  vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
  long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);

  for (; i < N; i++) {
    double v = ((double)A[i] / dx) - 1.0;
    long long c = (long long)v;
    if ((double)c < v) c += 1;
    sum += c;
  }

  return (K >= sum);
}
