/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4761
 * Dataset record id: teacher::codenet_b92ef9f7da6959e3_simple_seed::grounded_direct_v1
 * sample_id: codenet_b92ef9f7da6959e3_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict A,
                                           const float *restrict in,
                                           float *restrict out,
                                           int n) {
  double t = 1.0;
  for (int i = 0; i < n; ++i) {
    t *= (double)A[i];
  }

  double k = 0.0;
  float scale = (float)(t + k);

  for (int i = 0; i < n; ++i) {
    out[i] = in[i] * scale;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const long long *restrict A, const float *restrict in, float *restrict out, int n)
{
  double t = 1.0;
  for (int i = 0; i < n; ++i) {
    t *= (double)A[i];
  }

  double k = 0.0;
  float scale = (float)(t + k);

  const float *in_ptr = in;
  float *out_ptr = out;
  for (int i = 0; i < n;) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
    vfloat32m1_t vin = __riscv_vle32_v_f32m1(in_ptr, vl);
    vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vin, scale, vl);
    __riscv_vse32_v_f32m1(out_ptr, vout, vl);
    in_ptr += vl;
    out_ptr += vl;
    i += (int)vl;
  }
}
