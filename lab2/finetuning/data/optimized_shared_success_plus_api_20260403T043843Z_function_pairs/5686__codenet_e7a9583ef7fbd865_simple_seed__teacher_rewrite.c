/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5686
 * Dataset record id: teacher::codenet_e7a9583ef7fbd865_simple_seed::grounded_direct_v1
 * sample_id: codenet_e7a9583ef7fbd865_simple_seed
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
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n) {
  extern double sqrt(double);

  for (int idx = 0; idx < n; ++idx) {
    double v = (double)in[idx];
    int x;
    if (!(v == v)) {
      x = 0;
    } else if (v > 2147483647.0) {
      x = 2147483647;
    } else if (v < -2147483648.0) {
      x = (int)-2147483648.0;
    } else {
      x = (int)v;
    }

    int is_prime = (x % 2 != 0);

    double num = sqrt((double)x);
    int limit = (num == num && num > 0.0) ? (int)num : 0;

    for (int d = 3; d <= limit; d += 2) {
      is_prime &= (x % d != 0);
    }

    out[idx] = is_prime ? 1.0f : 0.0f;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_simple_seed(const float *restrict in, float *restrict out, int n)
{
double sqrt(double);

  if (n <= 0)
    return;

  for (int i = 0; i < n; ) {
    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

    int32_t xbuf[vl];
    int32_t limitbuf[vl];
    int32_t primebuf[vl];
    int max_limit = 0;

    for (size_t j = 0; j < vl; ++j) {
      double v = (double)in[i + (int)j];
      int x;
      if (!(v == v)) {
        x = 0;
      } else if (v > 2147483647.0) {
        x = 2147483647;
      } else if (v < -2147483648.0) {
        x = (int)-2147483648.0;
      } else {
        x = (int)v;
      }

      int is_prime = (x % 2 != 0);

      double num = sqrt((double)x);
      int limit = (num == num && num > 0.0) ? (int)num : 0;
      if (limit > max_limit) max_limit = limit;

      xbuf[j] = x;
      limitbuf[j] = limit;
      primebuf[j] = is_prime;
    }

    vint32m1_t vx = __riscv_vle32_v_i32m1(xbuf, vl);
    vint32m1_t vlimit = __riscv_vle32_v_i32m1(limitbuf, vl);
    vint32m1_t vprime_i = __riscv_vle32_v_i32m1(primebuf, vl);
    vbool32_t m_prime = __riscv_vmsne_vx_i32m1_b32(vprime_i, 0, vl);

    for (int d = 3; d <= max_limit; d += 2) {
      vbool32_t m_active = __riscv_vmsge_vx_i32m1_b32(vlimit, d, vl);
      vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
      vbool32_t m_rem_ne0 = __riscv_vmsne_vx_i32m1_b32(vrem, 0, vl);
      vbool32_t m_not_active = __riscv_vmnot_m_b32(m_active, vl);
      vbool32_t m_ok = __riscv_vmor_mm_b32(m_rem_ne0, m_not_active, vl);
      m_prime = __riscv_vmand_mm_b32(m_prime, m_ok, vl);
    }

    vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
    vint32m1_t vout_i = __riscv_vmerge_vvm_i32m1(v0, v1, m_prime, vl);
    vfloat32m1_t vout = __riscv_vfcvt_f_x_v_f32m1(vout_i, vl);
    __riscv_vse32_v_f32m1(out + i, vout, vl);

    i += (int)vl;
  }
}
