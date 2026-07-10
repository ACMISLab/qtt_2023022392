/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3660
 * Dataset record id: teacher::codenet_8c365f2249cfc307_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c365f2249cfc307_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n)
{
  for (int idx = 0; idx < n; ++idx) {
    int v = (int)in[idx];
    int is_prime = (v == 2) ? 1 : ((v < 2 || ((v & 1) == 0)) ? 0 : 1);

    for (int d = 3; d <= (v / d); d += 2) {
      is_prime &= (v % d != 0);
    }

    out[idx] = is_prime ? 1.0f : 0.0f;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n)
{
  int idx = 0;
  while (idx < n) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));

    vfloat32m1_t vin = __riscv_vle32_v_f32m1(in + idx, vl);
    vint32m1_t vv = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

    vbool32_t meq2 = __riscv_vmseq_vx_i32m1_b32(vv, 2, vl);
    vbool32_t mgt2 = __riscv_vmsgt_vx_i32m1_b32(vv, 2, vl);
    vint32m1_t vand1 = __riscv_vand_vx_i32m1(vv, 1, vl);
    vbool32_t modd = __riscv_vmseq_vx_i32m1_b32(vand1, 1, vl);

    vbool32_t prime = __riscv_vmor_mm_b32(meq2, __riscv_vmand_mm_b32(mgt2, modd, vl), vl);

    for (int d = 3; ; d += 2) {
      vint32m1_t vquot = __riscv_vdiv_vx_i32m1(vv, d, vl);
      vbool32_t mcont = __riscv_vmsge_vx_i32m1_b32(vquot, d, vl);
      vbool32_t mcheck = __riscv_vmand_mm_b32(prime, mcont, vl);
      if (__riscv_vfirst_m_b32(mcheck, vl) < 0) break;

      vint32m1_t vrem = __riscv_vrem_vx_i32m1(vv, d, vl);
      vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
      vbool32_t mcomp = __riscv_vmand_mm_b32(mcheck, mdiv, vl);
      prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(mcomp, vl), vl);
      if (__riscv_vfirst_m_b32(prime, vl) < 0) break;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vone = __riscv_vfmv_v_f_f32m1(1.0f, vl);
    vfloat32m1_t vout = __riscv_vmerge_vvm_f32m1(vzero, vone, prime, vl);
    __riscv_vse32_v_f32m1(out + idx, vout, vl);
    idx += (int)vl;
  }
}
