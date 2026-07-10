/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5906
 * Dataset record id: teacher::codenet_fa7f6783a859e1a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa7f6783a859e1a4_simple_seed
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
void tsumeru(const int *src, int *dst) {
  for (int c = 0; c < 5; ++c) {
    dst[c] = src[c] + 1;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tsumeru(const int *src, int *dst)
{
  size_t vl = __riscv_vsetvl_e32m2(5);
  if (vl == 5) {
    vint32m2_t v = __riscv_vle32_v_i32m2((const int32_t *)src, vl);
    v = __riscv_vadd_vx_i32m2(v, 1, vl);
    __riscv_vse32_v_i32m2((int32_t *)dst, v, vl);
    return;
  }

  for (int c = 0; c < 5; ++c) dst[c] = src[c] + 1;
}
