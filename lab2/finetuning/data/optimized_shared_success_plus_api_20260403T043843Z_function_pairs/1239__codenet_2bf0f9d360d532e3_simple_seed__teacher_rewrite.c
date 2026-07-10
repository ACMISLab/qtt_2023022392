/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1239
 * Dataset record id: teacher::codenet_2bf0f9d360d532e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_2bf0f9d360d532e3_simple_seed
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
double solve_simple_seed_fp_v1(int n, const float *restrict t, int *restrict lim, int lim_cap) {
  long long sumt = 0;
  for (int i = 0; i < n; ++i) sumt += (long long)(t[i] * 2.0f);

  int len = (sumt >= 0 && sumt + 1 <= (long long)lim_cap) ? (int)(sumt + 1) : lim_cap;
  for (int i = 0; i < len; ++i) lim[i] = 1000000;

  int nowt = 0;
  (void)nowt;
  return (double)sumt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double solve_simple_seed_fp_v1(int n, const float *restrict t, int *restrict lim, int lim_cap)
{
  long long sumt = 0;

  if (n > 0) {
    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0LL, vlmax);

    for (int i = 0; i < n;) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
      vfloat32m1_t vt = __riscv_vle32_v_f32m1(t + i, vl);
      vt = __riscv_vfmul_vf_f32m1(vt, 2.0f, vl);
      vint64m2_t vi = __riscv_vfwcvt_rtz_x_f_v_i64m2(vt, vl);

      size_t vl64 = __riscv_vsetvl_e64m2(vl);
      vacc = __riscv_vadd_vv_i64m2(vacc, vi, vl64);
      i += (int)vl;
    }

    size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0LL, vl64);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl64);
    sumt = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
  }

  int len = (sumt >= 0 && sumt + 1 <= (long long)lim_cap) ? (int)(sumt + 1) : lim_cap;
  for (int i = 0; i < len;) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(len - i));
    vint32m4_t vfill = __riscv_vmv_v_x_i32m4(1000000, vl);
    __riscv_vse32_v_i32m4((int32_t *)(lim + i), vfill, vl);
    i += (int)vl;
  }

  int nowt = 0;
  (void)nowt;
  return (double)sumt;
}
