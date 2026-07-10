/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5156
 * Dataset record id: teacher::codenet_cbec721bc1e4836f_simple_seed::grounded_direct_v1
 * sample_id: codenet_cbec721bc1e4836f_simple_seed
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
double min1(const float *restrict x, const float *restrict y, int n) {
  double res = 0.0;
  for (int i = 0; i < n; ++i) {
    float d = x[i] - y[i];
    res += (double)(d < 0.0f ? -d : d);
  }
  return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double min1(const float *restrict x, const float *restrict y, int n)
{
  if (n <= 0) {
    return 0.0;
  }

  size_t len = (size_t)n;
  size_t vlmax = __riscv_vsetvl_e32m1(len);
  vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

  for (size_t i = 0; i < len;) {
    size_t vl = __riscv_vsetvl_e32m1(len - i);
    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
    vfloat32m1_t vd = __riscv_vfsub_vv_f32m1(vx, vy, vl);
    vfloat32m1_t vabs = __riscv_vfsgnjx_vv_f32m1(vd, vd, vl);
    vfloat64m2_t vabs64 = __riscv_vfwcvt_f_f_v_f64m2(vabs, vl);
    vacc = __riscv_vfadd_vv_f64m2(vacc, vabs64, vl);
    i += vl;
  }

  size_t vl = __riscv_vsetvl_e32m1(vlmax);
  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
  vfloat64m1_t vsum = __riscv_vfredosum_vs_f64m2_f64m1(vacc, vzero, vl);
  return __riscv_vfmv_f_s_f64m1_f64(vsum);
}
