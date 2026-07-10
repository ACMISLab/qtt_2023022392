/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1161
 * Dataset record id: teacher::codenet_2943e0b03b80b54a_simple_seed::grounded_direct_v1
 * sample_id: codenet_2943e0b03b80b54a_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n) {
  for (int idx = 0; idx < n; ++idx) {
    int x = (int)in[idx];

    int do_test = (x > 2) & (x & 1);
    int is_prime = (x == 2) | do_test;

    for (int d = 3; d <= x / d; d += 2) {
      int keep = (x % d) != 0;
      is_prime &= do_test ? keep : 1;
    }

    is_prime &= (x >= 2);
    out[idx] = is_prime ? 1.0 : 0.0;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const double *restrict in, double *restrict out, int n)
{
  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

    vfloat64m1_t vin = __riscv_vle64_v_f64m1(in + i, vl);
    vint64m1_t vx = __riscv_vfcvt_x_f_v_i64m1(vin, vl);

    vbool64_t m_eq2 = __riscv_vmseq_vx_i64m1_b64(vx, 2, vl);
    vbool64_t m_gt2 = __riscv_vmsgt_vx_i64m1_b64(vx, 2, vl);
    vbool64_t m_odd = __riscv_vmsne_vx_i64m1_b64(__riscv_vand_vx_i64m1(vx, 1, vl), 0, vl);
    vbool64_t m_do_test = __riscv_vmand_mm_b64(m_gt2, m_odd, vl);

    vbool64_t m_prime = __riscv_vmor_mm_b64(m_eq2, m_do_test, vl);

    for (int d = 3; d <= 46340; d += 2) {
      int64_t d2 = (int64_t)d * (int64_t)d;
      vbool64_t m_need = __riscv_vmand_mm_b64(m_prime, __riscv_vmsge_vx_i64m1_b64(vx, d2, vl), vl);
      if (__riscv_vcpop_m_b64(m_need, vl) == 0) {
        break;
      }

      vint64m1_t vrem = __riscv_vrem_vx_i64m1(vx, (int64_t)d, vl);
      vbool64_t m_div = __riscv_vmseq_vx_i64m1_b64(vrem, 0, vl);
      vbool64_t m_comp = __riscv_vmand_mm_b64(m_need, m_div, vl);
      m_prime = __riscv_vmand_mm_b64(m_prime, __riscv_vmnot_m_b64(m_comp, vl), vl);
    }

    m_prime = __riscv_vmand_mm_b64(m_prime, __riscv_vmsge_vx_i64m1_b64(vx, 2, vl), vl);

    vint64m1_t vout_i = __riscv_vmv_v_x_i64m1(0, vl);
    vout_i = __riscv_vadd_vx_i64m1_m(m_prime, vout_i, 1, vl);
    __riscv_vse64_v_f64m1(out + i, __riscv_vfcvt_f_x_v_f64m1(vout_i, vl), vl);

    i += (int)vl;
  }
}
