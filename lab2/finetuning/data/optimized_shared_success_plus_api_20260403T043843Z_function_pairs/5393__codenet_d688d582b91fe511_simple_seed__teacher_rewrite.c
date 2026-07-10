/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5393
 * Dataset record id: teacher::codenet_d688d582b91fe511_simple_seed::grounded_direct_v1
 * sample_id: codenet_d688d582b91fe511_simple_seed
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
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n, int x, unsigned int y, int MOD) {
  int ans = 1;

  int digit = 0;
  unsigned int tmp = y;
  while (tmp != 0u) {
    digit++;
    tmp >>= 1;
  }

  if (MOD != 0) {
    x %= MOD;
    for (int i = 0; i < digit; i++) {
      if (((y >> i) & 1u) == 1u) ans = (int)(((long long)ans * (long long)x) % (long long)MOD);
      x = (int)(((long long)x * (long long)x) % (long long)MOD);
    }
  } else {
    ans = 0;
  }

  float scale = (float)ans;
  for (int i = 0; i < n; ++i) {
    out[i] = in[i] * scale;
  }

  return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n, int x, unsigned int y, int MOD)
{
    int ans = 1;

    if (MOD != 0) {
        x %= MOD;
        unsigned int exp = y;
        while (exp != 0u) {
            if (exp & 1u) {
                ans = (int)(((long long)ans * (long long)x) % (long long)MOD);
            }
            exp >>= 1;
            if (exp == 0u) {
                break;
            }
            x = (int)(((long long)x * (long long)x) % (long long)MOD);
        }
    } else {
        ans = 0;
    }

    float scale = (float)ans;
    if (n > 0) {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
            vfloat32m8_t vin = __riscv_vle32_v_f32m8(in + i, vl);
            vfloat32m8_t vout = __riscv_vfmul_vf_f32m8(vin, scale, vl);
            __riscv_vse32_v_f32m8(out + i, vout, vl);
            i += (int)vl;
        }
    }

    return ans;
}
