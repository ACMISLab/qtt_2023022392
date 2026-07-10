/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1336
 * Dataset record id: teacher::codenet_2fb3931c8f5a5697_simple_seed::grounded_direct_v1
 * sample_id: codenet_2fb3931c8f5a5697_simple_seed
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
double calc(double x, const double *restrict v, const double *restrict t, const double *restrict prefixT, int n) {
  double retV = 1.0e300;

  for (int i = 0; i <= n + 1; ++i) {
    double currentT = prefixT[i];
    double endT = currentT + t[i];

    double dist = (x < currentT) ? (currentT - x) : ((x > endT) ? (x - endT) : 0.0);
    double cand = v[i] + dist;
    retV = (cand < retV) ? cand : retV;
  }

  if (x >= prefixT[n + 2]) {
    retV = 0.0;
  }
  return retV;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double calc(double x, const double *restrict v, const double *restrict t, const double *restrict prefixT, int n)
{
  int limit = n + 2;

  size_t vlmax = __riscv_vsetvl_e64m1((size_t)limit);
  vfloat64m1_t v_min = __riscv_vfmv_v_f_f64m1(1.0e300, vlmax);

  for (int i = 0; i < limit; ) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));

    vfloat64m1_t v_curT = __riscv_vle64_v_f64m1(prefixT + i, vl);
    vfloat64m1_t v_t = __riscv_vle64_v_f64m1(t + i, vl);
    vfloat64m1_t v_endT = __riscv_vfadd_vv_f64m1(v_curT, v_t, vl);

    vfloat64m1_t v_left = __riscv_vfsub_vf_f64m1(v_curT, x, vl);        /* currentT - x */
    vfloat64m1_t v_end_minus_x = __riscv_vfsub_vf_f64m1(v_endT, x, vl);  /* endT - x */
    vfloat64m1_t v_right = __riscv_vfmul_vf_f64m1(v_end_minus_x, -1.0, vl); /* x - endT */

    vbool64_t m_left = __riscv_vmfgt_vf_f64m1_b64(v_curT, x, vl);  /* x < currentT */
    vbool64_t m_right = __riscv_vmflt_vf_f64m1_b64(v_endT, x, vl); /* x > endT */

    vfloat64m1_t v_zero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t v_dist = __riscv_vmerge_vvm_f64m1(v_zero, v_right, m_right, vl);
    v_dist = __riscv_vmerge_vvm_f64m1(v_dist, v_left, m_left, vl);

    vfloat64m1_t v_v = __riscv_vle64_v_f64m1(v + i, vl);
    vfloat64m1_t v_cand = __riscv_vfadd_vv_f64m1(v_v, v_dist, vl);
    v_min = __riscv_vfmin_vv_f64m1(v_min, v_cand, vl);

    i += (int)vl;
  }

  vfloat64m1_t v_acc = __riscv_vfmv_v_f_f64m1(1.0e300, vlmax);
  vfloat64m1_t v_red = __riscv_vfredmin_vs_f64m1_f64m1(v_min, v_acc, vlmax);
  double retV = __riscv_vfmv_f_s_f64m1_f64(v_red);

  if (x >= prefixT[n + 2]) {
    retV = 0.0;
  }
  return retV;
}
