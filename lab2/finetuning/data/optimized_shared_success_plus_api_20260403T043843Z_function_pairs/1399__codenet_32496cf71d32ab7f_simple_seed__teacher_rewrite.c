/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1399
 * Dataset record id: teacher::codenet_32496cf71d32ab7f_simple_seed::grounded_direct_v1
 * sample_id: codenet_32496cf71d32ab7f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int select_min_ratio_f32(const float *num, const float *den, int n) {
  if (!num || !den || n <= 0) return -1;
  const float eps = 1e-12f;
  int ret = 0;
  float min_ratio = num[0] / (den[0] + eps);
  for (int i = 1; i < n; ++i) {
    float ratio = num[i] / (den[i] + eps);
    if (ratio < min_ratio) {
      min_ratio = ratio;
      ret = i;
    }
  }
  return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_min_ratio_f32(const float *num, const float *den, int n)
{
  if (!num || !den || n <= 0) return -1;
  const float eps = 1e-12f;

  const float r0 = num[0] / (den[0] + eps);
  if (r0 != r0) return 0;

  const unsigned long long max_key = ~0ULL;
  const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
  const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
  vuint64m2_t vbest = __riscv_vmv_v_x_u64m2(max_key, vlmax);

  for (size_t i = 0; i < (size_t)n; i += vlmax) {
    const size_t rem = (size_t)n - i;
    const vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned int)rem, vlmax);

    const vfloat32m1_t vnum = __riscv_vle32_v_f32m1_m(m_active, num + i, vlmax);
    const vfloat32m1_t vden = __riscv_vle32_v_f32m1_m(m_active, den + i, vlmax);
    const vfloat32m1_t vratio = __riscv_vfdiv_vv_f32m1(vnum, __riscv_vfadd_vf_f32m1(vden, eps, vlmax), vlmax);

    const vbool32_t m_nan = __riscv_vmfne_vv_f32m1_b32(vratio, vratio, vlmax);

    vuint32m1_t ubits = __riscv_vreinterpret_v_f32m1_u32m1(vratio);
    const vbool32_t m_zero = __riscv_vmfeq_vf_f32m1_b32(vratio, 0.0f, vlmax);
    ubits = __riscv_vmerge_vxm_u32m1(ubits, 0u, m_zero, vlmax);

    const vuint32m1_t signbit = __riscv_vand_vx_u32m1(ubits, 0x80000000u, vlmax);
    const vbool32_t m_sign = __riscv_vmsne_vx_u32m1_b32(signbit, 0u, vlmax);
    const vuint32m1_t u_pos = __riscv_vxor_vx_u32m1(ubits, 0x80000000u, vlmax);
    const vuint32m1_t u_neg = __riscv_vnot_v_u32m1(ubits, vlmax);
    const vuint32m1_t u_ord = __riscv_vmerge_vvm_u32m1(u_pos, u_neg, m_sign, vlmax);

    const vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (unsigned int)i, vlmax);
    vuint64m2_t hi = __riscv_vzext_vf2_u64m2(u_ord, vlmax);
    hi = __riscv_vsll_vx_u64m2(hi, 32, vlmax);
    const vuint64m2_t lo = __riscv_vzext_vf2_u64m2(vidx, vlmax);
    vuint64m2_t vkey = __riscv_vor_vv_u64m2(hi, lo, vlmax);

    const vbool32_t m_bad = __riscv_vmor_mm_b32(m_nan, __riscv_vmnot_m_b32(m_active, vlmax), vlmax);
    vkey = __riscv_vmerge_vxm_u64m2(vkey, max_key, m_bad, vlmax);

    vbest = __riscv_vminu_vv_u64m2(vbest, vkey, vlmax);
  }

  const vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(max_key, 1);
  const vuint64m1_t vred = __riscv_vredminu_vs_u64m2_u64m1(vbest, vinit, vlmax);
  const unsigned long long best_key = __riscv_vmv_x_s_u64m1_u64(vred);
  return (int)(unsigned int)best_key;
}
