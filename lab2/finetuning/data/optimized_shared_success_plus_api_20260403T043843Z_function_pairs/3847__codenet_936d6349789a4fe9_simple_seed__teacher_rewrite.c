/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3847
 * Dataset record id: teacher::codenet_936d6349789a4fe9_simple_seed::grounded_direct_v1
 * sample_id: codenet_936d6349789a4fe9_simple_seed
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
int is_prime_odd_scan(int n, int n_, int *divisible_flags) {
  int i = 3;
  int k = 0;
  int is_prime = (n > 1) && ((n == 2) || ((n & 1) != 0));
  while (i <= n_) {
    int hit = (n % i == 0);
    divisible_flags[k] = hit;
    is_prime = is_prime && !hit;
    i += 2;
    k += 1;
  }
  return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_odd_scan(int n, int n_, int *divisible_flags)
{
  int is_prime = (n > 1) && ((n == 2) || ((n & 1) != 0));
  if (n_ < 3) return is_prime;

  int total = ((n_ - 3) / 2) + 1;
  if (total <= 0) return is_prime;

  size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
  if (vlmax == 0) {
    for (int k = 0; k < total; ++k) {
      int d = 3 + (k << 1);
      int hit = ((n % d) == 0);
      divisible_flags[k] = hit;
      if (hit) is_prime = 0;
    }
    return is_prime;
  }

  const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
  const vint32m1_t vid_i = __riscv_vreinterpret_v_u32m1_i32m1(vid);
  const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
  const vint32m1_t vn = __riscv_vmv_v_x_i32m1((int32_t)n, vlmax);
  vint32m1_t vacc = vzero;

  const int step = (int)vlmax;
  int k = 0;
  while (k < total) {
    size_t remaining = (size_t)(total - k);
    vbool32_t m_active =
        __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

    vint32m1_t vindex = __riscv_vadd_vx_i32m1(vid_i, (int32_t)k, vlmax);
    vint32m1_t vd = __riscv_vadd_vx_i32m1(
        __riscv_vmul_vx_i32m1(vindex, 2, vlmax), 3, vlmax);

    vint32m1_t rem = __riscv_vrem_vv_i32m1_m(m_active, vn, vd, vlmax);
    vbool32_t rem_zero = __riscv_vmseq_vx_i32m1_b32(rem, 0, vlmax);
    vbool32_t m_hit = __riscv_vmand_mm_b32(rem_zero, m_active, vlmax);
    vint32m1_t vhits = __riscv_vmerge_vxm_i32m1(vzero, 1, m_hit, vlmax);

    size_t vl_store = remaining < vlmax ? remaining : vlmax;
    __riscv_vse32_v_i32m1((int32_t *)divisible_flags + k, vhits, vl_store);

    vacc = __riscv_vadd_vv_i32m1(vacc, vhits, vlmax);
    k += step;
  }

  vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
  int sum = __riscv_vmv_x_s_i32m1_i32(vsum);
  if (sum != 0) is_prime = 0;
  return is_prime;
}
