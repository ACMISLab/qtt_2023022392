/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6984
 * Dataset record id: teacher::codenet_9e183fc1f65dd3b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_9e183fc1f65dd3b9_simple_seed
 * split: val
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
double simple_seed(const double *vec, int n, double *dp) {
  if (!vec || !dp || n <= 0) return 0.0;
  dp[0] = 1.0;
  for (int j = 1; j <= n; ++j) dp[j] = 0.0;
  for (int i = 0; i < n; ++i) {
    double p = vec[i];
    double q = 1.0 - p;
    for (int j = i + 1; j > 0; --j) dp[j] = dp[j] * q + dp[j - 1] * p;
    dp[0] *= q;
  }
  return 1.0 - dp[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(const double *vec, int n, double *dp)
{
  if (!vec || !dp || n <= 0) return 0.0;

  dp[0] = 1.0;
  for (int j = 1; j <= n; ++j) dp[j] = 0.0;

  for (int i = 0; i < n; ++i) {
    double p = vec[i];
    double q = 1.0 - p;

    int j = i + 1;
    while (j > 0) {
      size_t vl = __riscv_vsetvl_e64m2((size_t)j);
      int start = j - (int)vl + 1;

      vfloat64m2_t vcur = __riscv_vle64_v_f64m2(dp + start, vl);
      vfloat64m2_t vprev = __riscv_vle64_v_f64m2(dp + start - 1, vl);

      vfloat64m2_t vout = __riscv_vfmul_vf_f64m2(vcur, q, vl);
      vout = __riscv_vfmacc_vf_f64m2(vout, p, vprev, vl);

      __riscv_vse64_v_f64m2(dp + start, vout, vl);
      j = start - 1;
    }

    dp[0] *= q;
  }

  return 1.0 - dp[0];
}
