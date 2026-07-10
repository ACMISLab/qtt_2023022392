/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5750
 * Dataset record id: teacher::codenet_ecae65dfdf1a1fd2_simple_seed::grounded_direct_v1
 * sample_id: codenet_ecae65dfdf1a1fd2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int simple_is_prime_from_array(const int *values, int idx) {
  int v = values[idx];
  int is_prime = (v > 1);
  is_prime = is_prime && ((v == 2) || (v % 2 != 0));
  for (int j = 3; j * j <= v; j += 2) {
    is_prime = is_prime && (v % j != 0);
  }
  return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_is_prime_from_array(const int *values, int idx)
{
  int v = values[idx];
  if (v <= 1) return 0;
  if (v == 2) return 1;
  if ((v & 1) == 0) return 0;

  int limit = (int)__builtin_sqrt((double)v);
  while ((int64_t)(limit + 1) * (int64_t)(limit + 1) <= (int64_t)v) ++limit;
  while ((int64_t)limit * (int64_t)limit > (int64_t)v) --limit;

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
  int32_t offsets[vlmax];
  for (size_t k = 0; k < vlmax; ++k) {
    offsets[k] = (int32_t)(2 * (int32_t)k);
  }

  int j = 3;
  while (j <= limit) {
    int remaining = ((limit - j) >> 1) + 1;
    size_t chunk = (size_t)remaining;
    if (chunk > vlmax) chunk = vlmax;

    size_t vl = __riscv_vsetvl_e32m1(chunk);
    vint32m1_t voff = __riscv_vle32_v_i32m1((const int32_t *)offsets, vl);
    vint32m1_t vbase = __riscv_vmv_v_x_i32m1((int32_t)j, vl);
    vint32m1_t vdivs = __riscv_vadd_vv_i32m1(vbase, voff, vl);

    vint32m1_t vv = __riscv_vmv_v_x_i32m1((int32_t)v, vl);
    vint32m1_t vrem = __riscv_vrem_vv_i32m1(vv, vdivs, vl);
    vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
    if (__riscv_vfirst_m_b32(mzero, vl) >= 0) return 0;

    j += (int)(vl * 2);
  }

  return 1;
}
