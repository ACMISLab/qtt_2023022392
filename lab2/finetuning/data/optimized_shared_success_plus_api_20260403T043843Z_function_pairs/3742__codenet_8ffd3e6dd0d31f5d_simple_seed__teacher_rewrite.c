/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3742
 * Dataset record id: teacher::codenet_8ffd3e6dd0d31f5d_simple_seed::grounded_direct_v1
 * sample_id: codenet_8ffd3e6dd0d31f5d_simple_seed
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
double f(double x, const double *v, const double *bounds, double *out, int N) {
  double V = 1.7976931348623157e308;
  for (int i = 0; i < N; ++i) {
    double li = bounds[2 * i];
    double ri = bounds[2 * i + 1];
    double d = (x < li) ? (li - x) : ((x <= ri) ? 0.0 : (x - ri));
    double cost = v[i] + d;
    out[i] = cost;
    if (cost < V) V = cost;
  }
  return V;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double f(double x, const double *v, const double *bounds, double *out, int N)
{
  double V = 1.7976931348623157e308;
  const ptrdiff_t stride = (ptrdiff_t)(2 * (ptrdiff_t)sizeof(double));

  const size_t vlmax = __riscv_vsetvlmax_e64m1();
  const vfloat64m1_t vx = __riscv_vfmv_v_f_f64m1(x, vlmax);
  const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vmin_acc = __riscv_vfmv_v_f_f64m1(V, vlmax);

  for (int i = 0; i < N; ) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)(N - i));

    vfloat64m1_t vv = __riscv_vle64_v_f64m1(v + i, vl);
    vfloat64m1_t vli = __riscv_vlse64_v_f64m1(bounds + (ptrdiff_t)(2 * i), stride, vl);
    vfloat64m1_t vri = __riscv_vlse64_v_f64m1(bounds + (ptrdiff_t)(2 * i + 1), stride, vl);

    vfloat64m1_t v_li_minus_x = __riscv_vfsub_vv_f64m1(vli, vx, vl);
    vfloat64m1_t v_x_minus_ri = __riscv_vfsub_vv_f64m1(vx, vri, vl);

    vfloat64m1_t vpos1 = __riscv_vfmax_vv_f64m1(v_li_minus_x, vzero, vl);
    vfloat64m1_t vpos2 = __riscv_vfmax_vv_f64m1(v_x_minus_ri, vzero, vl);
    vfloat64m1_t vd = __riscv_vfadd_vv_f64m1(vpos1, vpos2, vl);

    vfloat64m1_t vcost = __riscv_vfadd_vv_f64m1(vv, vd, vl);
    __riscv_vse64_v_f64m1(out + i, vcost, vl);

    vmin_acc = __riscv_vfmin_vv_f64m1(vmin_acc, vcost, vl);

    i += (int)vl;
  }

  vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(V, vlmax);
  vfloat64m1_t vred = __riscv_vfredmin_vs_f64m1_f64m1(vmin_acc, vacc, vlmax);
  return __riscv_vfmv_f_s_f64m1_f64(vred);
}
