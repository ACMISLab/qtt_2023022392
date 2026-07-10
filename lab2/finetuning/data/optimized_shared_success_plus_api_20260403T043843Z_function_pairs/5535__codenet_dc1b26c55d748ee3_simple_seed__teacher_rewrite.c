/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5535
 * Dataset record id: teacher::codenet_dc1b26c55d748ee3_simple_seed::grounded_direct_v1
 * sample_id: codenet_dc1b26c55d748ee3_simple_seed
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
int read_int_from_str(const char *s) {
  int ret = 0;
  int i = 0;
  while (s[i] != '\0' && (s[i] < '0' || s[i] > '9')) i++;
  while (s[i] >= '0' && s[i] <= '9') {
    ret = ret * 10 + (s[i] - '0');
    i++;
  }
  return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int read_int_from_str(const char *s)
{
  const unsigned char *p = (const unsigned char *)s;

  for (;;) {
    size_t vl = __riscv_vsetvl_e8m8(64);
    vuint8m8_t bytes = __riscv_vle8_v_u8m8(p, vl);

    vbool1_t mlt0 = __riscv_vmsltu_vx_u8m8_b1(bytes, (unsigned char)'0', vl);
    vbool1_t mge0 = __riscv_vmnot_m_b1(mlt0, vl);
    vbool1_t mle9 = __riscv_vmsleu_vx_u8m8_b1(bytes, (unsigned char)'9', vl);
    vbool1_t mdigit = __riscv_vmand_mm_b1(mge0, mle9, vl);

    long idx_digit = __riscv_vfirst_m_b1(mdigit, vl);
    vbool1_t mzero = __riscv_vmseq_vx_u8m8_b1(bytes, 0, vl);
    long idx_zero = __riscv_vfirst_m_b1(mzero, vl);

    if (idx_zero >= 0 && (idx_digit < 0 || idx_zero < idx_digit))
      return 0;
    if (idx_digit >= 0) {
      p += (size_t)idx_digit;
      break;
    }
    p += vl;
  }

  int ret = 0;
  while (*p >= (unsigned char)'0' && *p <= (unsigned char)'9') {
    ret = ret * 10 + (int)(*p - (unsigned char)'0');
    ++p;
  }
  return ret;
}
