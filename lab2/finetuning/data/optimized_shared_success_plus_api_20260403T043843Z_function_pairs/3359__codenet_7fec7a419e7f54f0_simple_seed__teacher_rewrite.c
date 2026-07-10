/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3359
 * Dataset record id: teacher::codenet_7fec7a419e7f54f0_simple_seed::grounded_direct_v1
 * sample_id: codenet_7fec7a419e7f54f0_simple_seed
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
double CalcManhattanDistance(const float *restrict x, const float *restrict y, int n) {
  double d = 0.0;
  for (int i = 0; i < n; ++i) {
    const double diff = (double)x[i] - (double)y[i];
    const double e = diff >= 0.0 ? diff : -diff;
    d += e;
  }
  return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double CalcManhattanDistance(const float *restrict x, const float *restrict y, int n)
{
  if (n <= 0) {
    return 0.0;
  }

  int i = 0;
  size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
  vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

  while (i < n) {
    size_t avl = (size_t)(n - i);
    size_t vl = __riscv_vsetvl_e64m2(avl);

    vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
    vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

    vfloat64m2_t dx = __riscv_vfwcvt_f_f_v_f64m2(vx, vl);
    vfloat64m2_t dy = __riscv_vfwcvt_f_f_v_f64m2(vy, vl);
    vfloat64m2_t diff = __riscv_vfsub_vv_f64m2(dx, dy, vl);
    vfloat64m2_t ad = __riscv_vfabs_v_f64m2(diff, vl);
    vacc = __riscv_vfadd_vv_f64m2(vacc, ad, vl);

    i += (int)vl;
  }

  vlmax = __riscv_vsetvl_e64m2((size_t)-1);
  vfloat64m1_t red = __riscv_vfredusum_vs_f64m2_f64m1(vacc, __riscv_vfmv_v_f_f64m1(0.0, 1), vlmax);
  return __riscv_vfmv_f_s_f64m1_f64(red);
}
