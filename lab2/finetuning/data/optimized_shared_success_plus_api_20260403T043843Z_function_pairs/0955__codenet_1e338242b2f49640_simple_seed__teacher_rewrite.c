/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0955
 * Dataset record id: teacher::codenet_1e338242b2f49640_simple_seed::grounded_direct_v1
 * sample_id: codenet_1e338242b2f49640_simple_seed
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
int codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n, long long num) {
  double sqrt(double);

  int is_prime = 1;

  if (num < 2) {
    is_prime = 0;
  } else if (num == 2) {
    is_prime = 1;
  } else if ((num % 2LL) == 0) {
    is_prime = 0;  // 偶数はあらかじめ除く
  } else {
    double sqrtNum = sqrt((double)num);
    for (long long i = 3; (double)i <= sqrtNum; i += 2) {
      is_prime &= ((num % i) != 0);
    }
  }

  {
    float scale = is_prime ? 1.001f : 0.999f;
    for (int i = 0; i < n; ++i) {
      out[i] = in[i] * scale;
    }
  }

  return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(float *restrict out, const float *restrict in, int n, long long num) {
  double sqrt(double);

  int is_prime = 1;

  if (num < 2) {
    is_prime = 0;
  } else if (num == 2) {
    is_prime = 1;
  } else if ((num % 2LL) == 0) {
    is_prime = 0;
  } else {
    double sqrtNum = sqrt((double)num);
    for (long long i = 3; (double)i <= sqrtNum; i += 2) {
      is_prime &= ((num % i) != 0);
    }
  }

  {
    float scale = is_prime ? 1.001f : 0.999f;
    if (n > 0) {
      const float *pin = in;
      float *pout = out;
      int remaining = n;
      while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)remaining);
        vfloat32m4_t vin = __riscv_vle32_v_f32m4(pin, vl);
        vfloat32m4_t vout = __riscv_vfmul_vf_f32m4(vin, scale, vl);
        __riscv_vse32_v_f32m4(pout, vout, vl);
        pin += vl;
        pout += vl;
        remaining -= (int)vl;
      }
    }
  }

  return is_prime;
}
