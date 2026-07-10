/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1188
 * Dataset record id: teacher::codenet_2a77234f62e25d7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a77234f62e25d7d_simple_seed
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
void codenet_simple_seed_fp_v1(const float *restrict a, float *restrict b, int n, long long m) {
  long long dig = 0;
  long long digsum = 0;
  unsigned long long temp = (m < 0) ? (unsigned long long)(-(m + 1)) + 1ull : (unsigned long long)m;

  while (temp > 0ull) {
    dig++;
    digsum += (long long)(temp % 10ull);
    temp /= 10ull;
  }

  if (dig == 0) dig = 1;
  if (digsum == 0) digsum = 1;
  if (n < 0) n = 0;
  if (dig > (long long)n) dig = (long long)n;

  double sun = (double)m / (double)digsum;

  for (int i = 0; i < (int)dig; i++) {
    b[i] = (float)((double)a[i] * sun);
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const float *restrict a, float *restrict b, int n, long long m)
{
  long long dig = 0;
  long long digsum = 0;
  unsigned long long temp =
      (m < 0) ? (unsigned long long)(-(m + 1)) + 1ull : (unsigned long long)m;

  while (temp > 0ull) {
    dig++;
    digsum += (long long)(temp % 10ull);
    temp /= 10ull;
  }

  if (dig == 0) dig = 1;
  if (digsum == 0) digsum = 1;
  if (n < 0) n = 0;
  if (dig > (long long)n) dig = (long long)n;

  double sun = (double)m / (double)digsum;
  float sunf = (float)sun;

  int limit = (int)dig;
  for (int i = 0; i < limit;) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
    vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
    vfloat32m1_t vb = __riscv_vfmul_vf_f32m1(va, sunf, vl);
    __riscv_vse32_v_f32m1(b + i, vb, vl);
    i += (int)vl;
  }
}
