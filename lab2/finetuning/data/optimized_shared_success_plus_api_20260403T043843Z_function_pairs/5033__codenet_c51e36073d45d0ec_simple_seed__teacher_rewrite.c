/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5033
 * Dataset record id: teacher::codenet_c51e36073d45d0ec_simple_seed::grounded_direct_v1
 * sample_id: codenet_c51e36073d45d0ec_simple_seed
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
double minkomax(int n, const double *restrict x, const double *restrict y) {
  if (n <= 0) return 0.0;
  double d = 0.0;
  for (int i = 0; i < n; ++i) {
    double tmp = x[i] - y[i];
    tmp = (tmp < 0.0) ? -tmp : tmp;
    d = (d < tmp) ? tmp : d;
  }
  return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkomax(int n, const double *restrict x, const double *restrict y)
{
  if (n <= 0)
    return 0.0;

  const size_t count = (size_t)n;
  const size_t vlmax = __riscv_vsetvl_e64m1(count);
  const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
  vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

  size_t i = 0;
  for (; i + vlmax <= count; i += vlmax) {
    vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
    vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);
    vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
    vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vlmax);
    vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vlmax);
  }

  const size_t rem = count - i;
  if (rem) {
    vbool64_t mrem = __riscv_vmsltu_vx_u64m1_b64(vid, rem, vlmax);
    vfloat64m1_t vx = __riscv_vle64_v_f64m1_m(mrem, x + i, vlmax);
    vfloat64m1_t vy = __riscv_vle64_v_f64m1_m(mrem, y + i, vlmax);
    vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
    vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vlmax);

    vbool64_t mgt = __riscv_vmfgt_vv_f64m1_b64(vabs, vmax, vlmax);
    mgt = __riscv_vmand_mm_b64(mgt, mrem, vlmax);
    vmax = __riscv_vmerge_vvm_f64m1(vmax, vabs, mgt, vlmax);
  }

  vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
  vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vlmax);
  return __riscv_vfmv_f_s_f64m1_f64(vred);
}
