/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6330
 * Dataset record id: teacher::codenet_44d44d88d524aabe_simple_seed::skeleton_first_v1
 * sample_id: codenet_44d44d88d524aabe_simple_seed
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
_Bool c(const double *restrict a, int n, long k, double m) {
  long cnt = 0;
  for (int i = 0; i < n; ++i) {
    double ai = a[i];
    double q = ai / m;
    cnt += (long)q;
    if ((double)((int)q) * m == ai) cnt--;
  }
  return cnt <= k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool c(const double *restrict a, int n, long k, double m)
{
  if (n <= 0) return 0 <= k;

  const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
  const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
  const vfloat64m1_t vzero_f = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  const vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vlmax);

  vint64m1_t vacc = vzero_i;

  for (size_t i = 0; i < (size_t)n; i += vlmax) {
    const size_t remaining = (size_t)n - i;
    const vbool64_t mvalid = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vlmax);

    vfloat64m1_t va = __riscv_vle64_v_f64m1_m(mvalid, a + i, vlmax);
    va = __riscv_vmerge_vvm_f64m1(vzero_f, va, mvalid, vlmax);

    vfloat64m1_t vq = __riscv_vfdiv_vf_f64m1(va, m, vlmax);
    vint64m1_t vql = __riscv_vfcvt_rtz_x_f_v_i64m1(vq, vlmax);

    vfloat64m1_t vqf = __riscv_vfcvt_f_x_v_f64m1(vql, vlmax);
    vfloat64m1_t vprod = __riscv_vfmul_vf_f64m1(vqf, m, vlmax);
    vbool64_t meq = __riscv_vmfeq_vv_f64m1_b64(vprod, va, vlmax);
    meq = __riscv_vmand_mm_b64(meq, mvalid, vlmax);

    vint64m1_t vdecr = __riscv_vmerge_vxm_i64m1(vzero_i, 1, meq, vlmax);
    vint64m1_t vadj = __riscv_vsub_vv_i64m1(vql, vdecr, vlmax);
    vacc = __riscv_vadd_vv_i64m1(vacc, vadj, vlmax);
  }

  vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, vzero_i, vlmax);
  long tmp[1];
  __riscv_vse64_v_i64m1((int64_t *)(void *)tmp, vred, 1);
  return tmp[0] <= k;
}
