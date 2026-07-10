/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7020
 * Dataset record id: teacher::codenet_ad289a2349b33d12_simple_seed::grounded_direct_v1
 * sample_id: codenet_ad289a2349b33d12_simple_seed
 * split: val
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
int rvv_seed_prime_count_fp_v1(const float *restrict nums, int n)
{
  double sqrt(double);

  int prime_cnt = 0;

  for (int i = 0; i < n; ++i)
  {
    int x = (int)nums[i];
    int max_div = (int)sqrt((double)x);

    int is_prime = 1;
    for (int d = 2; d <= max_div; ++d)
    {
      is_prime &= (x % d) != 0;
    }

    prime_cnt += is_prime;
  }

  return prime_cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_seed_prime_count_fp_v1(const float *restrict nums, int n)
{
  double sqrt(double);

  if (n <= 0) return 0;

  size_t vl = __riscv_vsetvlmax_e32m1();
  int step = (int)vl;

  vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
  vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0u, vl);
  vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
  vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);

  int32_t xbuf[step];
  uint32_t maxbuf[step];

  for (int base = 0; base < n; base += step) {
    vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vl);
    vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)n, vl);

    uint32_t max_global = 0;
    for (int l = 0; l < step; ++l) {
      int idx = base + l;
      if (idx < n) {
        int x = (int)nums[idx];
        int md = (int)sqrt((double)x);
        xbuf[l] = (int32_t)x;
        maxbuf[l] = (uint32_t)md;
        if ((uint32_t)md > max_global) max_global = (uint32_t)md;
      } else {
        xbuf[l] = 0;
        maxbuf[l] = 0;
      }
    }

    vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)xbuf, vl);
    vuint32m1_t vmax = __riscv_vle32_v_u32m1((const uint32_t *)maxbuf, vl);

    vbool32_t m_prime = m_active;

    for (uint32_t d = 2; d <= max_global; ++d) {
      vbool32_t m_lt = __riscv_vmsltu_vx_u32m1_b32(vmax, d, vl);
      vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);
      vbool32_t m_check = __riscv_vmand_mm_b32(m_prime, m_ge, vl);
      if (__riscv_vcpop_m_b32(m_check, vl) == 0) continue;

      vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, (int32_t)d, vl);
      vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
      vbool32_t m_kill = __riscv_vmand_mm_b32(m_check, m_div, vl);
      vbool32_t m_keep = __riscv_vmnot_m_b32(m_kill, vl);
      m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl);
    }

    acc = __riscv_vadd_vx_u32m1_m(m_prime, acc, 1u, vl);
  }

  vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(acc, vzero_u, vl);
  return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
