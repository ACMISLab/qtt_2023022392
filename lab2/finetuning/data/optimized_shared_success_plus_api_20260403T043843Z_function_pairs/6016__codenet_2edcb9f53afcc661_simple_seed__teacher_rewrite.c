/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6016
 * Dataset record id: teacher::codenet_2edcb9f53afcc661_simple_seed::whitelist_strict_v1
 * sample_id: codenet_2edcb9f53afcc661_simple_seed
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
double codenet_simple_seed_fp_v1_simple_seed(double *restrict vec, int n) {
  if (!vec || n <= 0) return 0.0;

  for (int i = 1; i < n; ++i) {
    double key = vec[i];
    int j = i - 1;
    while (j >= 0 && vec[j] > key) {
      vec[j + 1] = vec[j];
      --j;
    }
    vec[j + 1] = key;
  }

  if (n == 1) return vec[0];

  double ans = (vec[0] + vec[1]) * 0.5;
  for (int i = 2; i < n; ++i) {
    ans = (ans + vec[i]) * 0.5;
  }
  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1_simple_seed(double *restrict vec, int n)
{
  if (!vec || n <= 0) return 0.0;

  for (int i = 1; i < n; ++i) {
    double key = vec[i];
    int j = i - 1;
    while (j >= 0) {
      size_t remaining = (size_t)(j + 1);
      size_t vl = __riscv_vsetvl_e64m1(remaining);

      int start = (j + 1) - (int)vl;
      vfloat64m1_t v = __riscv_vle64_v_f64m1(vec + start, vl);

      vuint64m1_t idx = __riscv_vid_v_u64m1(vl);
      vuint64m1_t ridx = __riscv_vrsub_vx_u64m1(idx, (uint64_t)(vl - 1), vl);
      vfloat64m1_t vrev = __riscv_vrgather_vv_f64m1(v, ridx, vl);

      vbool64_t gt = __riscv_vmfgt_vf_f64m1_b64(vrev, key, vl);
      vbool64_t not_gt = __riscv_vmnot_m_b64(gt, vl);
      long pos_rev = __riscv_vfirst_m_b64(not_gt, vl);
      if (pos_rev >= 0) {
        j = start + ((int)vl - 1 - (int)pos_rev);
        break;
      }
      j = start - 1;
    }
    int pos = j + 1;
    if (pos != i) {
      size_t k = (size_t)(i - pos);
      while (k > 0) {
        size_t vl = __riscv_vsetvl_e64m1(k);
        size_t off = k - vl;
        vfloat64m1_t v = __riscv_vle64_v_f64m1(vec + pos + (int)off, vl);
        __riscv_vse64_v_f64m1(vec + pos + (int)off + 1, v, vl);
        k = off;
      }

      vec[pos] = key;
    }
  }

  if (n == 1) return vec[0];

  double ans = (vec[0] + vec[1]) * 0.5;
  for (int i = 2; i < n; ++i) {
    ans = (ans + vec[i]) * 0.5;
  }
  return ans;
}
