/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4063
 * Dataset record id: teacher::codenet_9c6a87026616ef0d_simple_seed::grounded_direct_v1
 * sample_id: codenet_9c6a87026616ef0d_simple_seed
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
void prime_mask_step_ll(const long long *x, int n, long long d, int *mask) {
  for (int i = 0; i < n; ++i) {
    long long v = x[i];
    int active = (v > 1) && (d > 1) && (d <= v / d);
    int keep = 1 - (active && (v % d == 0));
    mask[i] = mask[i] * keep;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_mask_step_ll(const long long *x, int n, long long d, int *mask)
{
  if (n <= 0) return;
  if (d <= 1) return;

  int i = 0;
  while (i < n) {
    size_t vl = __riscv_vsetvl_e64m2((size_t)(n - i));

    vint64m2_t vx = __riscv_vle64_v_i64m2((const int64_t *)(x + i), vl);
    vbool32_t m_vgt1 = __riscv_vmsgt_vx_i64m2_b32(vx, (int64_t)1, vl);

    vint64m2_t vq = __riscv_vdiv_vx_i64m2(vx, (int64_t)d, vl);
    vbool32_t m_qge_d = __riscv_vmsge_vx_i64m2_b32(vq, (int64_t)d, vl);
    vbool32_t m_active = __riscv_vmand_mm_b32(m_vgt1, m_qge_d, vl);

    vint64m2_t vqd = __riscv_vmul_vx_i64m2(vq, (int64_t)d, vl);
    vint64m2_t vrem = __riscv_vsub_vv_i64m2(vx, vqd, vl);
    vbool32_t m_rem0 = __riscv_vmseq_vx_i64m2_b32(vrem, (int64_t)0, vl);

    vbool32_t m_to_zero = __riscv_vmand_mm_b32(m_active, m_rem0, vl);

    __riscv_vsetvl_e32m1(vl);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    __riscv_vse32_v_i32m1_m(m_to_zero, (int32_t *)(mask + i), vzero, vl);

    i += (int)vl;
  }
}
