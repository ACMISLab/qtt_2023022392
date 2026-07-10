/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2310
 * Dataset record id: teacher::codenet_53e3c8cee359fe4f_simple_seed::grounded_direct_v1
 * sample_id: codenet_53e3c8cee359fe4f_simple_seed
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
int codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n,
                             unsigned int x, unsigned int y, unsigned int MOD) {
  extern double log(double);

  int ans = 1;
  int digit = (int)((log((double)y) / log((double)2) / 1 + 1));

  x %= MOD;
  for (unsigned int i = 0; i < (unsigned int)digit; i++) {
    if (((y >> i) & 1u) == 1u) ans = (int)(((unsigned long long)ans * x) % MOD);
    x = (unsigned int)(((unsigned long long)x * x) % MOD);
  }

  float scale = (float)ans;
  for (int i = 0; i < n; ++i) {
    out[i] = in[i] * scale;
  }

  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n, unsigned int x, unsigned int y, unsigned int MOD)
{
double log(double);

  int ans = 1;
  int digit = (int)((log((double)y) / log((double)2) / 1 + 1));

  x %= MOD;
  for (unsigned int i = 0; i < (unsigned int)digit; i++) {
    if (((y >> i) & 1u) == 1u)
      ans = (int)(((unsigned long long)ans * x) % MOD);
    x = (unsigned int)(((unsigned long long)x * x) % MOD);
  }

  float scale = (float)ans;
  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
    vfloat32m8_t vin = __riscv_vle32_v_f32m8(in + i, vl);
    vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vin, scale, vl);
    __riscv_vse32_v_f32m8(out + i, vout, vl);
    i += (int)vl;
  }

  return ans;
}
