/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0706
 * Dataset record id: teacher::codenet_0a310fc06adf9173_simple_seed::grounded_direct_v1
 * sample_id: codenet_0a310fc06adf9173_simple_seed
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
double simple_seed_fp_v1_retry_v1(const int *t, const double *v, double *out, int n) {
  long long sumt = 0;
  double ans = 0.0;
  for (int i = 0; i < n; ++i) {
    sumt += (long long)t[i] * 2;
    double val = v[i] * 2.0 + (double)t[i] * 0.5;
    out[i] = val;
    ans += val;
  }
  return ans + (double)sumt * 1e-9;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp_v1_retry_v1(const int *t, const double *v, double *out, int n)
{
  if (n <= 0) return 0.0;

  const size_t n_u = (size_t)n;
  const size_t vlmax = __riscv_vsetvlmax_e64m1();

  vfloat64m1_t v_ans = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vint64m1_t v_sumt = __riscv_vmv_v_x_i64m1(0, vlmax);

  for (size_t i = 0; i < n_u; ) {
    const size_t vl = __riscv_vsetvl_e64m1(n_u - i);

    const vfloat64m1_t vv = __riscv_vle64_v_f64m1(v + i, vl);
    const vint32mf2_t vt32 = __riscv_vle32_v_i32mf2((const int32_t *)(t + i), vl);
    const vint64m1_t vt64 = __riscv_vwadd_vx_i64m1(vt32, 0, vl);
    v_sumt = __riscv_vadd_vv_i64m1(v_sumt, __riscv_vsll_vx_i64m1(vt64, 1, vl), vl);

    const vfloat64m1_t vt_f = __riscv_vfcvt_f_x_v_f64m1(vt64, vl);
    const vfloat64m1_t val =
        __riscv_vfadd_vv_f64m1(__riscv_vfmul_vf_f64m1(vv, 2.0, vl),
                              __riscv_vfmul_vf_f64m1(vt_f, 0.5, vl), vl);
    __riscv_vse64_v_f64m1(out + i, val, vl);
    v_ans = __riscv_vfadd_vv_f64m1(v_ans, val, vl);

    i += vl;
  }

  const vfloat64m1_t vzero_d = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  const vfloat64m1_t red_ans = __riscv_vfredosum_vs_f64m1_f64m1(v_ans, vzero_d, vlmax);
  const double ans = __riscv_vfmv_f_s_f64m1_f64(red_ans);

  const vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vlmax);
  const vint64m1_t red_sumt = __riscv_vredsum_vs_i64m1_i64m1(v_sumt, vzero_i, vlmax);
  const long long sumt = __riscv_vmv_x_s_i64m1_i64(red_sumt);

  return ans + (double)sumt * 1e-9;
}
