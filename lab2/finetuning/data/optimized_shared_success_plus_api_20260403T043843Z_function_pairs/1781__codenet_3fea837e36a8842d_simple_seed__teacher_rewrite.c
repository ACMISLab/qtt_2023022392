/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1781
 * Dataset record id: teacher::codenet_3fea837e36a8842d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3fea837e36a8842d_simple_seed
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
void codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n, int x) {
  double sqrt(double);

  int is_prime = 1;
  if (x <= 1) {
    is_prime = 0;
  } else if (x == 2) {
    is_prime = 1;
  } else if ((x & 1) == 0) {
    is_prime = 0;
  } else {
    int i = 3;
    while (is_prime && i <= sqrt((double)x)) {
      if (x % i == 0) {
        is_prime = 0;
      }
      i += 2;
    }
  }

  int idx = 0;
  while (idx < n) {
    float v = in[idx];
    out[idx] = is_prime ? v : -v;
    idx++;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1(const float *restrict in, float *restrict out, int n, int x)
{
  double sqrt(double);

  int is_prime = 1;
  if (x <= 1) {
    is_prime = 0;
  } else if (x == 2) {
    is_prime = 1;
  } else if ((x & 1) == 0) {
    is_prime = 0;
  } else {
    int i = 3;
    while (is_prime && i <= (int)sqrt((double)x)) {
      if (x % i == 0) {
        is_prime = 0;
      }
      i += 2;
    }
  }

  int idx = 0;
  if (is_prime) {
    while (idx < n) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
      vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
      __riscv_vse32_v_f32m1(out + idx, vin, vl);
      idx += (int)vl;
    }
  } else {
    while (idx < n) {
      size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
      vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
      vfloat32m1_t vout = __riscv_vfneg_v_f32m1(vin, vl);
      __riscv_vse32_v_f32m1(out + idx, vout, vl);
      idx += (int)vl;
    }
  }
}
