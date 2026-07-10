/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4342
 * Dataset record id: teacher::codenet_a691b3c9d1951d2d_simple_seed::grounded_direct_v1
 * sample_id: codenet_a691b3c9d1951d2d_simple_seed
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
int rvv_simple_seed_fp_v1(const double *restrict x, const double *restrict y, int m, double *restrict out) {
  if (m <= 0) return 0;

  double mn = 1.7976931348623157e308; /* ~DBL_MAX */
  int k = 0;

  for (int i = m - 1; i >= 0; --i) {
    const double yi = y[i];
    if (yi <= mn) {
      mn = yi;
      out[k++] = x[i];
    }
  }

  for (int l = 0, r = k - 1; l < r; ++l, --r) {
    const double tmp = out[l];
    out[l] = out[r];
    out[r] = tmp;
  }

  return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_simple_seed_fp_v1(const double *restrict x, const double *restrict y, int m, double *restrict out)
{
  if (m <= 0) return 0;

  double mn = 1.7976931348623157e308;
  int k = 0;

  for (int i = m - 1; i >= 0; --i) {
    const double yi = y[i];
    if (yi <= mn) {
      mn = yi;
      out[k++] = x[i];
    }
  }

  int left = 0;
  const int nswap = k >> 1;
  while (left < nswap) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)(nswap - left));
    vfloat64m1_t vleft = __riscv_vle64_v_f64m1(out + left, vl);

    const int rbase = k - left - (int)vl;
    vfloat64m1_t vright = __riscv_vle64_v_f64m1(out + rbase, vl);

    vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
    vuint64m1_t ridx = __riscv_vrsub_vx_u64m1(vid, (uint64_t)(vl - 1), vl);

    vfloat64m1_t vleft_rev = __riscv_vrgather_vv_f64m1(vleft, ridx, vl);
    vfloat64m1_t vright_rev = __riscv_vrgather_vv_f64m1(vright, ridx, vl);

    __riscv_vse64_v_f64m1(out + left, vright_rev, vl);
    __riscv_vse64_v_f64m1(out + rbase, vleft_rev, vl);
    left += (int)vl;
  }

  return k;
}
