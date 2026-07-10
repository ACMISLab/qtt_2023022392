/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6329
 * Dataset record id: teacher::codenet_44210f46a2c49b96_simple_seed::skeleton_first_v1
 * sample_id: codenet_44210f46a2c49b96_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict ch, int psize) {
  double ans = 0.0;
  for (int i = 0; i < psize; ++i) {
    double v = ch[i];
    double a = (v < 0.0) ? -v : v;
    ans = (ans > a) ? ans : a;
  }
  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(const double *restrict ch, int psize)
{
  if (psize <= 0) return 0.0;

  const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
  const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
  const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

  vfloat64m1_t vmaxv = vzero;

  for (size_t i = 0; i < (size_t)psize; i += vlmax) {
    const size_t remaining = (size_t)psize - i;
    const vbool64_t m = __riscv_vmsltu_vx_u64m1_b64(vid, remaining, vlmax);

    vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(m, ch + i, vlmax);
    vx = __riscv_vmerge_vvm_f64m1(vzero, vx, m, vlmax);
    vfloat64m1_t va = __riscv_vfabs_v_f64m1(vx, vlmax);

    vmaxv = __riscv_vfmax_vv_f64m1(vmaxv, va, vlmax);
  }

  vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmaxv, vzero, vlmax);
  double tmp[1];
  __riscv_vse64_v_f64m1(tmp, vred, 1);
  return tmp[0];
}
