/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1863
 * Dataset record id: teacher::codenet_42a71ba8deb29e33_simple_seed::grounded_direct_v1
 * sample_id: codenet_42a71ba8deb29e33_simple_seed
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
double simple_seed_fp(int n, int k, double *restrict out) {
  if (n <= 0) return 0.0;

  const double inv_n = 1.0 / (double)n;
  double ans = 0.0;

  for (int i = 1; i <= n; ++i) {
    double tmp = inv_n;
    long long now = (long long)i;
    while (now < (long long)k) {
      now *= 2;
      tmp *= 0.5;
    }
    out[i - 1] = tmp;
    ans += tmp;
  }

  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp(int n, int k, double *restrict out)
{
  if (n <= 0) return 0.0;

  const double inv_n = 1.0 / (double)n;

  size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
  int vlmax_i = (int)vlmax;
  if (vlmax_i <= 0) {
    double ans = 0.0;
    for (int i = 1; i <= n; ++i) {
      double tmp = inv_n;
      long long now = (long long)i;
      while (now < (long long)k) {
        now *= 2;
        tmp *= 0.5;
      }
      out[i - 1] = tmp;
      ans += tmp;
    }
    return ans;
  }

  vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vinv = __riscv_vfmv_v_f_f64m1(inv_n, vlmax);
  vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);

  for (int base = 0; base < n; base += vlmax_i) {
    size_t remaining = (size_t)(n - base);
    vbool64_t active = __riscv_vmsltu_vx_u64m1_b64(vid, (unsigned long long)remaining, vlmax);

    vuint64m1_t vi_u = __riscv_vadd_vx_u64m1(vid, (unsigned long long)(base + 1), vlmax);
    vint64m1_t vnow = __riscv_vreinterpret_v_u64m1_i64m1(vi_u);

    vfloat64m1_t vtmp = vinv;
    vtmp = __riscv_vfmerge_vfm_f64m1(vtmp, 0.0, __riscv_vmnot_m_b64(active, vlmax), vlmax);

    for (;;) {
      vbool64_t m_lt = __riscv_vmslt_vx_i64m1_b64(vnow, (long long)k, vlmax);
      vbool64_t m = __riscv_vmand_mm_b64(active, m_lt, vlmax);
      if (__riscv_vcpop_m_b64(m, vlmax) == 0) break;
      vnow = __riscv_vadd_vv_i64m1_m(m, vnow, vnow, vlmax);
      vtmp = __riscv_vfmul_vf_f64m1_m(m, vtmp, 0.5, vlmax);
    }

    __riscv_vse64_v_f64m1_m(active, out + base, vtmp, vlmax);
    vacc = __riscv_vfadd_vv_f64m1(vacc, vtmp, vlmax);
  }

  vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
  return __riscv_vfmv_f_s_f64m1_f64(vred);
}
