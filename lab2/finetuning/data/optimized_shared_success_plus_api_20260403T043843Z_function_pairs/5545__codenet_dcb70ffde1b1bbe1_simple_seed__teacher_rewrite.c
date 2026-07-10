/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5545
 * Dataset record id: teacher::codenet_dcb70ffde1b1bbe1_simple_seed::grounded_direct_v1
 * sample_id: codenet_dcb70ffde1b1bbe1_simple_seed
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
double min2_fp(const float *restrict x, const float *restrict y, int n) {
  double res = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = (double)x[i] - (double)y[i];
    double a = __builtin_fabs(d);
    res += a * a;
  }
  return __builtin_sqrt(res);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double min2_fp(const float *restrict x, const float *restrict y, int n)
{
  if (n <= 0) {
    return 0.0;
  }

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
  vfloat64m2_t vsum = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

    vfloat64m2_t vx64 = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
    vfloat64m2_t vy64 = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
    vfloat64m2_t vdiff = __riscv_vfsub_vv_f64m2(vx64, vy64, vl);
    vfloat64m2_t vsq = __riscv_vfmul_vv_f64m2(vdiff, vdiff, vl);
    vsum = __riscv_vfadd_vv_f64m2(vsum, vsq, vl);

    i += (int)vl;
  }

  vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vred = __riscv_vfredusum_vs_f64m2_f64m1(vsum, vinit, vlmax);
  double res = __riscv_vfmv_f_s_f64m1_f64(vred);
  return __builtin_sqrt(res);
}
