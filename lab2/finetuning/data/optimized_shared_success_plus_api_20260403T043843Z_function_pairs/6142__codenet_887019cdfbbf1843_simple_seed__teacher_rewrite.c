/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6142
 * Dataset record id: teacher::codenet_887019cdfbbf1843_simple_seed::whitelist_strict_v1
 * sample_id: codenet_887019cdfbbf1843_simple_seed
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
int skip(const char *str, int idx) {
  while (str[idx] != '\0' &&
         str[idx] != '(' &&
         str[idx] != '[' &&
         str[idx] != ')' &&
         str[idx] != ']' &&
         str[idx] != '.') {
    idx++;
  }
  return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int skip(const char *str, int idx)
{
  const unsigned char *p = (const unsigned char *)str + (ptrdiff_t)idx;
  for (;;) {
    size_t vl = __riscv_vsetvl_e8m1((size_t)64);
    vuint8m1_t v = __riscv_vle8_v_u8m1(p, vl);

    vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
    vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'(', vl);
    vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'[', vl);
    vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)')', vl);
    vbool8_t m4 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)']', vl);
    vbool8_t m5 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'.', vl);
    m = __riscv_vmor_mm_b8(m, m1, vl);
    m = __riscv_vmor_mm_b8(m, m2, vl);
    m = __riscv_vmor_mm_b8(m, m3, vl);
    m = __riscv_vmor_mm_b8(m, m4, vl);
    m = __riscv_vmor_mm_b8(m, m5, vl);

    long pos = __riscv_vfirst_m_b8(m, vl);
    if (pos >= 0) {
      return idx + (int)pos;
    }
    p += vl;
    idx += (int)vl;
  }
}
