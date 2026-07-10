/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4081
 * Dataset record id: teacher::codenet_9d2f00df360d0600_simple_seed::grounded_direct_v1
 * sample_id: codenet_9d2f00df360d0600_simple_seed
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
int codenet_simple_seed_fp_v1(long long N, float *restrict out, int steps) {
  int len = 0;
  for (int k = 0; k < steps; ++k) {
    int active = (N > 0);
    double Nd = active ? (double)N : 0.0;
    double r = (-1.0 + __builtin_sqrt(1.0 + 8.0 * Nd)) * 0.5;
    long long i0 = (long long)r;
    long long i = i0 + ((double)i0 < r);
    long long chosen = active ? i : 0;
    N -= active ? chosen : 0;
    out[k] = (float)chosen;
    len += active;
  }
  return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int codenet_simple_seed_fp_v1(long long N, float *restrict out, int steps)
{
  if (steps <= 0) return 0;

  int len = 0;
  int k = 0;

  for (; k < steps && N > 0; ++k) {
    double Nd = (double)N;
    double r = (-1.0 + __builtin_sqrt(1.0 + 8.0 * Nd)) * 0.5;
    long long i0 = (long long)r;
    long long i = i0 + ((double)i0 < r);
    N -= i;
    out[k] = (float)i;
    len += 1;
  }

  for (; k < steps; ) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(steps - k));
    vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    __riscv_vse32_v_f32m1(out + k, vz, vl);
    k += (int)vl;
  }

  return len;
}
